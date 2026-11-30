"""Kaggle discovery, durable evidence, and notebook stage dispatch."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path

STAGES = ("prepare", "smoke", "task2b_train", "task1_compress",
          "task2a_attention", "task2c_cache", "task3_distill",
          "task3_evaluate", "collect")
GPU_STAGES = set(STAGES) - {"prepare", "smoke", "collect"}


class SourceMismatchError(RuntimeError):
    """Preserve valid evidence when a code/data revision changes."""


def atomic_json(path: Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()[:16]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=4)
def _code_hash(code_root: str) -> str:
    h=hashlib.sha256()
    for path in sorted((Path(code_root)/"pa4").glob("*.py")):
        h.update(path.name.encode());h.update(path.read_bytes())
    return h.hexdigest()


def source_signature(output: Path) -> str:
    root=Path(output)
    h=hashlib.sha256(_code_hash(str(Path(__file__).resolve().parents[1])).encode())
    for relative in ("prepared_assets/data/local_source_revisions.json",
                     "prepared_assets/SHA256SUMS.json"):
        path=root/relative
        if path.is_file():h.update(relative.encode());h.update(path.read_bytes())
    return h.hexdigest()[:20]


def mark_complete(output: Path, stage: str, run_id: str, files: list[Path], metadata: dict) -> Path:
    root = Path(output).resolve()
    signature=source_signature(root)
    manifest = {"stage": stage, "run_id": run_id, "run_key":digest([stage,run_id,signature]),
                "source_signature":signature,"metadata": metadata, "files": {}}
    for file in files:
        file = Path(file).resolve()
        relative = file.relative_to(root).as_posix()
        manifest["files"][relative] = {"size": file.stat().st_size, "sha256": sha256(file)}
    target = root / "evidence" / stage / f"{run_id}.json"
    atomic_json(target, manifest)
    return target


def validate_manifest(path: Path, root: Path, check_signature: bool=True) -> bool:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if check_signature and data.get("source_signature")!=source_signature(root):
            if validate_manifest(path,root,check_signature=False):
                raise SourceMismatchError(f"Existing valid evidence uses a different code/data signature: {path}. Preserve it in a separate output before rerunning changed code.")
            return False
        return (bool(data["files"])
            and data.get("run_key")==digest([data["stage"],data["run_id"],data["source_signature"]])
            and all(
            (root / name).is_file() and (root / name).stat().st_size == item["size"]
            and sha256(root / name) == item["sha256"]
            for name, item in data["files"].items()))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def restore(previous: Path | None, working: Path) -> list[str]:
    """Copy only validated evidence into a new writable output; never alter input."""
    if previous is None:
        return []
    previous, working = Path(previous), Path(working)
    if not previous.is_dir():
        raise FileNotFoundError(f"PREVIOUS_OUTPUT does not exist: {previous}")
    inherited = []
    for manifest in sorted((previous / "evidence").glob("*/*.json")):
        if not validate_manifest(manifest, previous, check_signature=False):
            continue
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for name in data["files"]:
            source, target = previous / name, working / name
            if target.exists():
                if sha256(source) != sha256(target):
                    raise ValueError(f"Conflicting restored evidence: {target}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        dest = working / manifest.relative_to(previous)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(manifest, dest)
        inherited.append(data["run_id"])
    return inherited


def collect(output: Path) -> dict:
    rows = []
    partial = []
    for path in sorted((Path(output) / "evidence").glob("*/*.json")):
        if validate_manifest(path, Path(output), check_signature=False):
            info=json.loads(path.read_text(encoding="utf-8"))
            (partial if info["stage"].startswith("partial_") else rows).append(info)
    result = {"validated_runs": len(rows), "partial_checkpoints":len(partial),"runs": rows,
              "partial": [{"stage":x["stage"],"run_id":x["run_id"],"metadata":x["metadata"]}
                          for x in partial]}
    atomic_json(Path(output) / "collection.json", result)
    return result


def latest_progress(output: Path, stage: str, run_id: str) -> Path | None:
    """Find the newest validated versioned checkpoint, including restored ones."""
    root=Path(output)
    directory=root/"evidence"/f"partial_{stage}"
    valid=[]
    for marker in directory.glob(f"{run_id}_step*.json"):
        if validate_manifest(marker,root):
            info=json.loads(marker.read_text(encoding="utf-8"))
            valid.append((int(marker.stem.rsplit("step",1)[1]),root/next(iter(info["files"]))))
    return max(valid)[1] if valid else None


def save_progress(output: Path, stage: str, run_id: str, step: int, write_checkpoint):
    """Keep two validated versions so failed new saves leave an older one intact."""
    root=Path(output)
    directory=root/stage/run_id
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/f"step_{step:06d}.pt"
    write_checkpoint(path)
    marker=mark_complete(root,f"partial_{stage}",f"{run_id}_step{step:06d}",[path],{"step":step})
    if not validate_manifest(marker,root):raise OSError("New checkpoint failed validation")
    previous=sorted((root/"evidence"/f"partial_{stage}").glob(f"{run_id}_step*.json"))
    for old in previous[:-2]:
        if validate_manifest(old,root):
            info=json.loads(old.read_text(encoding="utf-8"))
            for name in info["files"]:(root/name).unlink(missing_ok=True)
            old.unlink(missing_ok=True)
    return path


def locate_code() -> Path:
    own = Path(__file__).resolve().parents[1]
    if (own / "pa4" / "core.py").is_file():
        return own
    here = Path.cwd()
    if (here / "pa4" / "core.py").is_file():
        return here
    for root in [here, Path("/kaggle/input")]:
        if root.is_dir():
            for path in root.glob("**/pa4/core.py"):
                return path.parents[1]
    raise FileNotFoundError("Attach the complete Assignment-4 folder as a Kaggle input")


def locate_assets() -> Path | None:
    configured = os.environ.get("PA4_ASSET_ROOT")
    if configured:
        root = Path(configured)
        if (root / "scripts" / "setup_data.py").is_file():
            return root
        raise FileNotFoundError(f"PA4_ASSET_ROOT is missing scripts/setup_data.py: {root}")
    for root in [Path.cwd(), Path("/kaggle/input")]:
        if root.is_dir():
            for path in root.glob("**/scripts/setup_data.py"):
                if "pa4" in str(path).lower():
                    return path.parents[1]
    return None


def discover_previous_output(input_root: Path) -> Path:
    """Find the one attached notebook output containing PA4 evidence."""
    matches = sorted({path.parent.resolve() for path in Path(input_root).glob("**/pa4/evidence")
                      if path.is_dir()}) if Path(input_root).is_dir() else []
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one attached prior PA4 output under {input_root}; found {matches}")
    return matches[0]


@dataclass
class Context:
    stage: str
    run_ids: list[str] | None
    previous: Path | None
    code: Path
    assets: Path | None
    output: Path
    gpus: int
    started: float


def setup(stage: str, run_ids: list[str] | None, previous: str | None) -> Context:
    if stage not in (*STAGES, "all"):
        raise ValueError(f"Unknown STAGE {stage!r}; choose {STAGES} or 'all'")
    import torch
    code = locate_code()
    assets = locate_assets()
    output = Path("/kaggle/working/pa4") if Path("/kaggle/working").is_dir() else code / "local_output"
    output.mkdir(parents=True, exist_ok=True)
    previous_path = (discover_previous_output(Path(os.environ.get("PA4_INPUT_ROOT", "/kaggle/input")))
                     if previous == "AUTO" else Path(previous) if previous else None)
    ctx = Context(stage, run_ids, previous_path,
                  code, assets, output, torch.cuda.device_count(), time.time())
    inherited = restore(ctx.previous, output)
    prepared=output/"prepared_assets"
    if (prepared/"scripts"/"setup_data.py").is_file():
        ctx.assets=prepared
    print(json.dumps({"stage": stage, "run_ids": run_ids, "gpus": ctx.gpus,
        "code": str(code), "assets": str(assets) if assets else None,
        "output": str(output), "previous": str(previous_path) if previous_path else None, "restored": inherited,
        "missing": ["atml-pa4-datasets/scripts/setup_data.py"] if not assets else []}, indent=2), flush=True)
    return ctx


def selected(ctx: Context, stage: str) -> bool:
    return ctx.stage == stage or ctx.stage == "all" or (ctx.stage == "smoke" and stage == "smoke")


def require_assets(ctx: Context, stage: str) -> Path:
    if ctx.assets is None:
        raise FileNotFoundError(f"{stage} requires the course atml-pa4-datasets repository, including scripts/setup_data.py, official manifests, streams, JSONL files, prefix banks, and environment lock. Attach it as a Kaggle input.")
    return ctx.assets


def disk_preflight(output: Path, required_bytes: int, label: str) -> None:
    free = shutil.disk_usage(output).free
    print(f"{label}: peak disk estimate {required_bytes/2**30:.2f} GiB; free {free/2**30:.2f} GiB", flush=True)
    if required_bytes > free:
        raise OSError(f"{label} needs {required_bytes/2**30:.2f} GiB, only {free/2**30:.2f} GiB free")


def finish(ctx: Context) -> None:
    result = collect(ctx.output)
    from .aggregate import aggregate
    aggregate(ctx.output)
    print(f"Finished {ctx.stage} in {time.time()-ctx.started:.1f}s; validated runs={result['validated_runs']}; preserve {ctx.output}; free={shutil.disk_usage(ctx.output).free/2**30:.2f} GiB", flush=True)
