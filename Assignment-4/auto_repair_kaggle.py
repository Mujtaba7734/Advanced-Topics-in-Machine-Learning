"""Launch a private Kaggle saved run; invoke GPT-6 Sol only on a run error.

The agent edits the local Assignment-4 source, never Kaggle's live Draft Session.
After a verified local repair, this supervisor versions its private input dataset
and launches a fresh saved run. Use --previous-kernel to restore a last successful
PA4 output; failed-version partial output availability is not guaranteed.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from monitor_kaggle import notify, parse_status

ROOT = Path(__file__).resolve().parent
KERNEL_OWNER = "mujtabayaseen"
INPUT_DATASET = "mujtabayaseen/atml-pa4-agent-inputs"
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED", "CANCELED"}
HUMAN_GATE = ("intervention decision", "INTERVENTION_PREDICTION", "task2b_intervention_and_final")
RESOURCE_GATE = ("gpu quota", "time limit exceeded", "maximum runtime", "disk quota")


def redacted(value: str, token: str) -> str:
    if token:
        value = value.replace(token, "[REDACTED TOKEN]")
    return re.sub(r"KGAT_[A-Za-z0-9_-]+", "[REDACTED TOKEN]", value)


def kaggle(args: list[str], env: dict[str, str], check: bool = True, timeout: int = 600) -> tuple[int, str]:
    result = subprocess.run([sys.executable, "-m", "kaggle", *args],
                            capture_output=True, text=True, env=env, timeout=timeout, check=False)
    output = redacted((result.stdout or "") + (result.stderr or ""), env.get("KAGGLE_API_TOKEN", ""))
    if check and result.returncode:
        raise RuntimeError(f"Kaggle {' '.join(args[:2])} failed (exit {result.returncode}): {output[-1200:]}")
    return result.returncode, output


def build_code_zip(destination: Path) -> None:
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        for folder in ("pa4", "tests", "kaggle"):
            for path in sorted((ROOT / folder).rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts:
                    archive.write(path, (Path("Assignment-4") / path.relative_to(ROOT)).as_posix())
        for name in ("README.md", "AUDIT.md", "requirements.txt", "monitor_kaggle.py", "auto_repair_kaggle.py", "parallel_pa4.py"):
            archive.write(ROOT / name, (Path("Assignment-4") / name).as_posix())
    with ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise OSError("Code ZIP failed integrity check")


def stage_inputs(work: Path) -> Path:
    folder = work / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    build_code_zip(folder / "Assignment-4-code.zip")
    assets = ROOT / "atml-pa4-datasets.zip"
    if assets.is_file():
        shutil.copy2(assets, folder / assets.name)
    else:
        source = ROOT / "work" / "atml-pa4-datasets"
        if not (source / "scripts" / "setup_data.py").is_file():
            raise FileNotFoundError(f"Missing official asset ZIP or repository: {assets}, {source}")
        with ZipFile(folder / "atml-pa4-datasets.zip", "w", ZIP_DEFLATED) as archive:
            for path in sorted(source.rglob("*")):
                if path.is_file() and not any(part in (".git", "__pycache__") for part in path.parts):
                    archive.write(path, (Path("atml-pa4-datasets") / path.relative_to(source)).as_posix())
    (folder / "dataset-metadata.json").write_text(json.dumps({
        "title": "ATML PA4 Agent Inputs", "id": INPUT_DATASET,
        "licenses": [{"name": "unknown"}],
    }, indent=2), encoding="utf-8")
    return folder


def publish_inputs(folder: Path, env: dict[str, str], repair_number: int) -> None:
    _, listing = kaggle(["datasets", "list", "--mine", "--format", "json"], env)
    owned = json.loads(listing)
    if not isinstance(owned, list):
        raise RuntimeError("Kaggle returned an unexpected owned-dataset listing")
    exists = any(item.get("ref") == INPUT_DATASET for item in owned)
    if not exists:
        kaggle(["datasets", "create", "-p", str(folder)], env, timeout=1800)
        print(f"Created private dataset {INPUT_DATASET}", flush=True)
    else:
        kaggle(["datasets", "version", "-p", str(folder), "-m",
                f"PA4 agent source revision {repair_number}"], env, timeout=1800)
        print(f"Versioned private dataset {INPUT_DATASET}", flush=True)
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        code, status = kaggle(["datasets", "status", INPUT_DATASET, "--format", "json"], env, check=False)
        if code == 0:
            data = json.loads(status)
            value = str(data.get("status", "")).lower()
            if value in ("ready", "complete"):
                return
            if value in ("failed", "error"):
                raise RuntimeError(f"Input dataset processing failed: {status[-800:]}")
        elif "403" not in status and "404" not in status:
            raise RuntimeError(f"Input dataset status failed: {status[-800:]}")
        time.sleep(15)
    raise TimeoutError("Input dataset was not ready after 15 minutes")


def make_notebook(work: Path, stage: str, run_ids: list[str] | None,
                  previous_kernel: str | None, attempt: int) -> tuple[Path, str]:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    slug = f"atml-pa4-agent-{stamp}-a{attempt}"
    kernel = f"{KERNEL_OWNER}/{slug}"
    folder = work / slug
    folder.mkdir(parents=True, exist_ok=False)
    notebook = json.loads((ROOT / "kaggle" / "PA4_Run.ipynb").read_text(encoding="utf-8"))
    config = (f"STAGE = {stage!r}\nRUN_IDS = {run_ids!r}\n"
              f"PREVIOUS_OUTPUT = {'AUTO' if previous_kernel else None!r}\n"
              "INTERVENTION_CHOICE = None\nINTERVENTION_PREDICTION = None\nINTERVENTION_EVIDENCE = None\n")
    notebook["cells"][0]["source"] = config.splitlines(keepends=True)
    # A saved retry may start from clean storage, so prepare public data first.
    for index, cell in enumerate(notebook["cells"][:-1]):
        if cell.get("cell_type") == "markdown" and "".join(cell.get("source", [])).strip() == "## prepare":
            notebook["cells"][index + 1]["source"] = (
                "if STAGE not in ('smoke', 'collect'):\n"
                "    run_stage(ctx, 'prepare')\n"
                "else:\n"
                "    print('Skipping prepare', flush=True)\n"
            ).splitlines(keepends=True)
            break
    (folder / "PA4_Run.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    metadata = {
        "id": kernel, "title": slug.replace("-", " "), "code_file": "PA4_Run.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [INPUT_DATASET], "competition_sources": [],
        "kernel_sources": [previous_kernel] if previous_kernel else [], "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return folder, kernel


def wait_for_kernel(kernel: str, env: dict[str, str], poll_seconds: int) -> str:
    deadline = time.monotonic() + 12 * 3600 + 900
    last = None
    while time.monotonic() < deadline:
        code, output = kaggle(["kernels", "status", kernel], env, check=False)
        if code and "404" not in output:
            raise RuntimeError(f"Status request failed: {output[-800:]}")
        status = "NOT_FOUND" if code else parse_status(output)
        if status != last:
            print(f"{kernel}: {status}", flush=True)
            last = status
        if status in TERMINAL:
            return status
        time.sleep(poll_seconds)
    raise TimeoutError(f"Kaggle run did not reach a terminal state: {kernel}")


def run_local_checks() -> None:
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"],
                   cwd=ROOT, check=True, timeout=300)
    subprocess.run([sys.executable, "-m", "compileall", "-q", "pa4", "kaggle", "tests"],
                   cwd=ROOT, check=True, timeout=120)


def package_code_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted((ROOT / "pa4").glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def repair_decision(status: str, logs: str, attempt: int, max_repairs: int) -> str:
    """Call the model only for repairable Kaggle ERROR states, within a hard cap."""
    if status == "COMPLETE":
        return "complete"
    if status != "ERROR" or attempt >= max_repairs:
        return "stop"
    if any(word.lower() in logs.lower() for word in (*HUMAN_GATE, *RESOURCE_GATE)):
        return "stop"
    return "repair"


def call_repair_agent(log_file: Path, stage: str, attempt: int, token: str) -> None:
    codex = shutil.which("codex.cmd" if os.name == "nt" else "codex")
    if not codex:
        raise FileNotFoundError("Codex CLI is not installed")
    prompt = f"""A saved Kaggle run of ATML PA4 failed at stage {stage!r}.
Read the error log at {log_file}. Fix the root cause in this Assignment-4 workspace.
Use the handout and AUDIT.md; do not change datasets, seeds, metrics, or assignment protocol.
Do not remove the human Task 2B intervention decision gate. Do not write report prose.
Run cheap local tests. Do not launch GPU jobs, publish to Kaggle, or read credentials.
Return a concise account of changed files and tests. This is repair attempt {attempt}.
"""
    env = os.environ.copy()
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "KAGGLE_USERNAME"):
        env.pop(name, None)
    result = subprocess.run([codex, "exec", "-m", "gpt-6-sol", "-c",
                             "model_reasoning_effort=low", "-s", "workspace-write",
                             "--approve-for-me", "-C", str(ROOT), "-"],
                            input=prompt, text=True, capture_output=True, env=env,
                            timeout=3600, check=False)
    output = redacted((result.stdout or "") + (result.stderr or ""), token)
    (log_file.parent / f"codex_repair_{attempt}.log").write_text(output, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Codex repair agent failed (exit {result.returncode}); see local repair log")
    run_local_checks()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="prepare")
    parser.add_argument("--run-id", action="append", dest="run_ids")
    parser.add_argument("--previous-kernel", help="Last SUCCESSFUL notebook output to restore")
    parser.add_argument("--max-repairs", type=int, default=2)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true", help="Build local inputs and metadata only")
    parser.add_argument("--no-dialog", action="store_true")
    args = parser.parse_args()
    if args.max_repairs < 0 or args.max_repairs > 5 or args.poll_seconds < 10:
        parser.error("max repairs must be 0..5 and poll seconds at least 10")
    work = ROOT / "work" / "auto_repair"
    work.mkdir(parents=True, exist_ok=True)
    folder = stage_inputs(work)
    if args.dry_run:
        run, kernel = make_notebook(work, args.stage, args.run_ids, args.previous_kernel, 0)
        print(f"Dry run ready: {folder}, {run}, {kernel}; no Kaggle or Codex call made")
        return 0
    token = os.environ.get("KAGGLE_API_TOKEN") or getpass.getpass("Kaggle API token: ")
    if not token:
        raise RuntimeError("A Kaggle API token is required")
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = token
    run_local_checks()
    previous_kernel = args.previous_kernel
    for attempt in range(args.max_repairs + 1):
        folder = stage_inputs(work)
        publish_inputs(folder, env, attempt)
        run, kernel = make_notebook(work, args.stage, args.run_ids, previous_kernel, attempt)
        print(f"Launching private saved run {kernel} stage={args.stage}", flush=True)
        kaggle(["kernels", "push", "-p", str(run), "--accelerator", "NvidiaTeslaT4",
                "--timeout", "43200"], env, timeout=1800)
        status = wait_for_kernel(kernel, env, args.poll_seconds)
        if status == "COMPLETE":
            notify("PA4 saved run complete", f"{kernel} completed. Preserve its output before the next stage.",
                   not args.no_dialog)
            print(f"SUCCESSFUL_OUTPUT_KERNEL={kernel}", flush=True)
            return 0
        _, logs = kaggle(["kernels", "logs", kernel], env, check=False, timeout=300)
        log_file = work / f"{run.name}_kaggle.log"
        log_file.write_text(logs, encoding="utf-8")
        action = repair_decision(status, logs, attempt, args.max_repairs)
        if action == "stop" and attempt < args.max_repairs:
            notify("PA4 needs your input", f"{kernel} ended with {status}; see {log_file}", not args.no_dialog)
            return 1
        if action == "stop":
            notify("PA4 repair limit reached", f"{kernel} failed after {attempt} repairs; see {log_file}",
                   not args.no_dialog)
            return 1
        print(f"Kaggle ERROR: invoking GPT-6 Sol (low) once for {log_file}", flush=True)
        old_code_hash = package_code_hash()
        call_repair_agent(log_file, args.stage, attempt + 1, token)
        if package_code_hash() != old_code_hash and previous_kernel:
            print("Repair changed PA4 implementation code; next run starts from clean prepared data to avoid mixing source revisions.", flush=True)
            previous_kernel = None
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, FileNotFoundError, TimeoutError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"PA4 supervisor stopped: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)
