"""Schedule independent PA4 experiments across two isolated CUDA workers.

This file lives outside pa4/ so scheduling changes do not alter the scientific
code signature attached to completed experiments. Each child sees only one
physical GPU and can continue using the experiment code's cuda:0 convention.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace


PARALLEL_STAGES = {"task1_compress", "task2a_attention", "task2c_cache",
                   "task3_distill", "task3_evaluate"}


def split_jobs(jobs: list[str]) -> tuple[list[str], list[str]]:
    return jobs[::2], jobs[1::2]


def visible_gpus() -> tuple[str, str]:
    configured = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    devices = [value.strip() for value in configured.split(",") if value.strip()] if configured else ["0", "1"]
    if len(devices) < 2:
        raise RuntimeError(f"Two GPU devices are required, found {devices}")
    return devices[0], devices[1]


def _stream(process: subprocess.Popen, gpu: int) -> None:
    assert process.stdout is not None
    for line in process.stdout:
        print(f"[physical GPU {gpu}] {line}", end="", flush=True)


def _launch(ctx, stage: str, assignments: tuple[list, list]) -> list[dict]:
    import pa4
    package_root = Path(pa4.__path__[0]).resolve().parent
    scheduler_root = Path(__file__).resolve().parent
    devices = visible_gpus()
    processes = []
    readers = []
    for gpu, work in enumerate(assignments):
        if not work:
            continue
        payload = {"stage": stage, "work": work, "assets": str(ctx.assets),
                   "output": str(ctx.output), "code": str(ctx.code), "gpu": gpu}
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = devices[gpu]
        env["PYTHONUNBUFFERED"] = "1"
        command = [sys.executable, "-u", "-c",
                   "import sys; sys.path.insert(0,sys.argv[1]); sys.path.insert(1,sys.argv[2]); "
                   "from parallel_pa4 import worker_main; worker_main(sys.argv[3])",
                   str(package_root), str(scheduler_root), json.dumps(payload)]
        process = subprocess.Popen(command, env=env, cwd=str(ctx.output),
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        processes.append((gpu, process))
        reader = threading.Thread(target=_stream, args=(process, gpu), daemon=True)
        reader.start()
        readers.append(reader)
    codes = [(gpu, process.wait()) for gpu, process in processes]
    for reader in readers:
        reader.join()
    failed = [(gpu, code) for gpu, code in codes if code]
    if failed:
        raise RuntimeError(f"{stage} GPU workers failed: {failed}; completed evidence is retained")
    if stage == "task2a_attention":
        from pa4.core import atomic_json, mark_complete
        from pa4.attention import numerical_check
        checks = numerical_check("cuda:0")
        rows = []
        for gpu in (0, 1):
            path = Path(ctx.output) / "runs" / f"task2a_gpu{gpu}.json"
            rows.extend(json.loads(path.read_text(encoding="utf-8")))
        rows.sort(key=lambda row: (row["length"], row["dtype"],
                                    {"dense": 0, "tiled": 1, "sdpa": 2}[row["operator"]]))
        path = Path(ctx.output) / "runs" / "task2a_attention.json"
        atomic_json(path, {"checks": checks, "benchmarks": rows})
        mark_complete(ctx.output, "task2a_attention", "operator_grid", [path],
                      {"conditions": len(rows), "gpu_workers": 2})
    return [dict(gpu=gpu, exit_code=code) for gpu, code in codes]


def worker_main(payload_json: str) -> None:
    payload = json.loads(payload_json)
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("GPU worker must see exactly one isolated CUDA device")
    stage = payload["stage"]
    output = Path(payload["output"])
    if stage == "task2a_attention":
        from pa4.attention import benchmark
        from pa4.core import atomic_json
        rows = benchmark("cuda:0", lengths=payload["work"])
        atomic_json(output / "runs" / f"task2a_gpu{payload['gpu']}.json", rows)
    else:
        from pa4.runner import run_stage
        ctx = SimpleNamespace(stage=stage, run_ids=payload["work"],
                              assets=Path(payload["assets"]), output=output,
                              code=Path(payload["code"]), gpus=1)
        run_stage(ctx, stage)


def _check_existing_signature(ctx) -> None:
    from pa4.core import source_signature
    current = source_signature(ctx.output)
    evidence = Path(ctx.output) / "evidence"
    signatures = set()
    for marker in evidence.glob("*/*.json"):
        if marker.parent.name in ("prepare", "smoke") or marker.parent.name.startswith("partial_"):
            continue
        signatures.add(json.loads(marker.read_text(encoding="utf-8"))["source_signature"])
    if signatures and signatures != {current}:
        raise RuntimeError(
            f"Existing experiment evidence uses {sorted(signatures)}, but loaded code uses {current}. "
            "Keep the completed output and load its original runtime package before more experiments."
        )


def run_parallel_stage(ctx, stage: str) -> None:
    """Run prerequisites once, then partition independent jobs over both GPUs."""
    from pa4.runner import run_stage
    if stage not in PARALLEL_STAGES or ctx.gpus < 2:
        run_stage(ctx, stage)
        return
    _check_existing_signature(ctx)
    saved_run_ids = ctx.run_ids
    try:
        if stage == "task1_compress":
            from pa4.task1 import CONDITIONS
            jobs = list(CONDITIONS if saved_run_ids is None else saved_run_ids)
            if not jobs:
                return
            ctx.run_ids = ["baseline"]
            run_stage(ctx, stage)  # One calibration artifact; workers read it.
            remaining = [job for job in jobs if job != "baseline"]
        elif stage == "task2c_cache":
            from pa4.task2c import POLICIES
            jobs = list(POLICIES if saved_run_ids is None else saved_run_ids)
            if not jobs:
                return
            ctx.run_ids = ["fp16_full"]
            run_stage(ctx, stage)  # Creates the one shared packed benchmark.
            remaining = [job for job in jobs if job != "fp16_full"]
        elif stage == "task3_evaluate":
            from pa4.task3_eval import DRAFTS
            jobs = list(DRAFTS if saved_run_ids is None else saved_run_ids)
            if not jobs:
                return
            ctx.run_ids = ["original"]
            run_stage(ctx, stage)  # Builds the one shared exact prefix bank.
            remaining = [job for job in jobs if job != "original"]
        elif stage == "task3_distill":
            from pa4.task3 import run_ids
            remaining = list(run_ids() if saved_run_ids is None else saved_run_ids)
        else:
            remaining = [256, 512, 1024, 2048, 4096, 8192]
        if not remaining:
            return
        first, second = split_jobs(remaining)
        _launch(ctx, stage, (first, second))
    finally:
        ctx.run_ids = saved_run_ids
