"""Build the private two-GPU Task 1 continuation without launching it."""
from pathlib import Path
import json
import nbformat


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "kaggle" / "two_gpu_run"
DESTINATION.mkdir(parents=True, exist_ok=True)

notebook = nbformat.read(ROOT / "kaggle" / "PA4_Run.ipynb", as_version=4)
notebook.cells[0].source = (
    'STAGE = "task1_compress"\n'
    'RUN_IDS = None\n'
    'PREVIOUS_OUTPUT = "AUTO"\n'
    'INTERVENTION_CHOICE = None\n'
    'INTERVENTION_PREDICTION = None\n'
    'INTERVENTION_EVIDENCE = None'
)
nbformat.validate(notebook)
nbformat.write(notebook, DESTINATION / "PA4_Run.ipynb")
metadata = {
    "id": "mujtabayaseen/atml-pa4-two-gpu-continuation",
    "title": "ATML PA4 two GPU continuation",
    "code_file": "PA4_Run.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": True,
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": ["mujtabayaseen/atml-pa4-agent-inputs"],
    "kernel_sources": ["mujtabayaseen/atml-pa4-agent-20261121-190300-a0"],
    "competition_sources": [],
    "model_sources": [],
}
(DESTINATION / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(DESTINATION)
