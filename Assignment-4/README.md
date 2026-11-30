# ATML PA4 Kaggle implementation

**Status (21 November 2026):** The notebook's default smoke path and 21 local tests pass. The 100,000-sequence exact speculative Markov test passes (`p=0.293`); its deliberately wrong residual is rejected (`p<0.01`). No full Kaggle GPU run has been executed. See [AUDIT.md](AUDIT.md) for GPU checks and incomplete evidence before relying on real results.

## Files and Kaggle inputs

Main notebook: `kaggle/PA4_Run.ipynb`. The first editable code cell is its configuration. The notebook calls importable modules under `pa4/`; the experiment is not hidden in one cell.

With two T4s, `parallel_pa4.py` isolates one physical GPU per subprocess. Task 1 runs its baseline/calibration once, then splits the remaining conditions across both GPUs. Task 2A splits attention lengths. Task 2B already uses two GPU workers. Task 2C completes the shared FP16 reference and packed benchmark once, then splits the remaining policies. Task 3 distillation splits four independent runs; Task 3 evaluation builds the shared original bank once, then splits the four trained drafts. Preparation uses the official shared prefix-bank generator on one GPU; smoke and collection are CPU stages. The scheduler is outside `pa4/`, so scheduling changes do not alter the experiment code signature. Two-GPU GPU stages still require a Kaggle run for validation; local tests verify job assignment and device isolation only.

`kaggle/build_resume_notebook.py` prepares a private two-GPU continuation notebook with `STAGE="task1_compress"` and `PREVIOUS_OUTPUT="AUTO"`. Before using it, save the completed interactive Task 2B notebook with Kaggle **Quick Save** and the option to include output files. The continuation attaches that saved notebook output, copies its writable `pa4/_runtime_code` package, restores validated evidence, and preserves the intervention decision and three frozen gzip streams that are outside the evidence manifests. This preserves the Task 2B code signature while the scheduler partitions later work. Do not use a Quick Save without output files for recovery.

Attach the code and official asset ZIPs as Kaggle inputs. The notebook accepts either ZIPs left compressed or extracted folders. Its setup cell extracts recognized ZIPs into `/kaggle/working` and discovers `pa4/core.py` and `scripts/setup_data.py` automatically. The extracted layout is:

```text
/kaggle/input/pa4-code/Assignment-4/
  pa4/*.py
  tests/*.py
  kaggle/PA4_Run.ipynb
  requirements.txt

/kaggle/input/pa4-assets/atml-pa4-datasets/
  scripts/setup_data.py
  scripts/mqar_generator.py
  data/mqar/mqar_test.jsonl.gz
  data/mqar/mqar_development.jsonl.gz
  data/kv_retrieval/kv_retrieval_cases.jsonl.gz
  data/public_manifests/*
  data/short_form/*
  requirements-public.txt
```

The code and asset discovery accepts a different dataset slug or one fewer parent directory; it searches for `pa4/core.py` and `scripts/setup_data.py`. Package the top-level `pa4`, `tests`, `kaggle`, `requirements.txt`, `README.md`, and `AUDIT.md`; exclude `work/`, `local_output/`, `__pycache__/`, and model checkpoints. Use the [official course repository](https://github.com/AbDu11aHHH/atml-pa4-datasets) at commit `6a0a9ec9da7ef3d313ee3036cfec493886723644` for the asset input. Open `kaggle/PA4_Run.ipynb` as a Kaggle notebook, select **two T4 GPUs** if available (one GPU uses the same queue sequentially), turn **Internet on** for preparation and first model downloads, and click **Run All**.

`prepare` copies the read-only course input to `/kaggle/working/pa4/prepared_assets`, installs pinned requirements, calls the official `setup_data.py --public`, validates it with `check_setup.py`, and, on CUDA, calls `--prefix-banks`. The prepared copy holds `data/local_source_revisions.json` and should be preserved. The repo currently publishes fixed row IDs, not course-wide frozen public-data rows; the first materialization resolves Hugging Face commit hashes. Its `SHA256SUMS.json` references a missing `scripts/check_release_STAFF_LEGACY.py`; the other 22 listed files match after Windows line-ending normalization. The handout describes an exact-speculative prefix bank as supplied, while the repository explicitly leaves its creation to the student's sampler. This code generates that bank during Task 3 evaluation.

The official prefix-bank script passes `generator=` to `model.generate`, which the pinned Transformers 4.57 runtime rejects. Before prefix generation, `prepare` patches **only its writable copied script** to set the same per-prompt PyTorch seed and omit that unsupported argument. A failed prefix step can be rerun; completed public data files are reused.

## First-cell settings

Fresh local or Kaggle smoke test:

```python
STAGE = "smoke"
RUN_IDS = None
PREVIOUS_OUTPUT = None
INTERVENTION_CHOICE = None
INTERVENTION_PREDICTION = None
INTERVENTION_EVIDENCE = None
```

First real **two-GPU** Task 2B training session, after `prepare` has run in this session or its saved output has been restored:

```python
STAGE = "task2b_train"
RUN_IDS = ["mqar_dense_k4_mixed_seed6304", "mqar_window_k4_near_seed6304"]
PREVIOUS_OUTPUT = "/kaggle/input/pa4-prepare-output/pa4"
INTERVENTION_CHOICE = None
INTERVENTION_PREDICTION = None
INTERVENTION_EVIDENCE = None
```

The first run uses GPU 0 and the second GPU 1. `RUN_IDS=None` queues all 39 prescribed baseline configuration/seed runs; the three intervention runs are held until your decision is recorded. The full 42-ID grid is generated by `pa4.mqar.run_ids()`. Every run is independently resumable and each GPU worker receives a disjoint queue. With one GPU, the same list runs sequentially.

For a fresh Kaggle session, save the prior notebook's output **once before that session ends** using Kaggle **Save Version** with output files enabled. If code already ran in an interactive session, use **Quick Save with outputs** so Kaggle captures the existing `/kaggle/working/pa4` without rerunning the notebook. Attach that saved output as a read-only input to the new session, then set `PREVIOUS_OUTPUT` to the folder containing `evidence/`, for example `/kaggle/input/pa4-train-session-1/pa4`. Keep `STAGE` and `RUN_IDS` unchanged to resume. The notebook validates and copies inherited evidence into the new `/kaggle/working/pa4`; it never writes to the prior input. `collect` sees both restored and newly created evidence. The new saved output includes previously restored evidence and the prepared assets, so no older output attachment is needed after it is saved. The code input remains required; uncached Hugging Face model weights may need Internet or a separate model input. During **one** notebook session, stages pass the same working output directly; no Save Version, manual checkpoint download, or reattachment is needed between cells. Persistence set to Files or Variables and Files can help across interactive sessions, but it is not a GitHub or Hub backup; no code uploads outputs to either service.

Full pipeline option:

```python
STAGE = "all"
RUN_IDS = None
PREVIOUS_OUTPUT = None
INTERVENTION_CHOICE = None
INTERVENTION_PREDICTION = None
INTERVENTION_EVIDENCE = None
```

On the first `all` session the runner executes independent jobs and leaves the Task 2B final test pending. Inspect the saved **development** curves. In a later session, record your pre-test decision in the **same first cell**, for example:

```python
STAGE = "task2b_train"
RUN_IDS = [
    "mqar_intervention_k16_mixed_seed6304",
    "mqar_intervention_k16_mixed_seed6305",
    "mqar_intervention_k16_mixed_seed6306",
]
PREVIOUS_OUTPUT = "/kaggle/input/pa4-prior-output/pa4"
INTERVENTION_CHOICE = "two_local_two_global"
INTERVENTION_PREDICTION = "<your prediction before viewing final test>"
INTERVENTION_EVIDENCE = "<your development-run IDs and observed results>"
```

The choice uses two local and two global heads in each block, with unchanged trainable parameter count. The decision is timestamped and restored with evidence; a changed decision is rejected. The job then trains the intervention and scores final-test MQAR runs. Without the record, `all` reports itself incomplete and prints the invocation. No prediction is fabricated.

The `all` option can exceed a Kaggle session. Use selected `RUN_IDS` and saved-output continuation for long workloads. Task 1 IDs are in `pa4.task1.CONDITIONS`; Task 2C policy IDs in `pa4.task2c.POLICIES`; Task 3 distillation IDs in `pa4.task3.run_ids()`; Task 3 evaluation IDs in `pa4.task3_eval.DRAFTS`. Do not assume a whole-pipeline Run All has passed: it has **not** been run here.

## Outputs and storage

New results are written under `/kaggle/working/pa4`, including `evidence/`, `prepared_assets/`, `mqar/`, `task1/`, `task2c/`, `task3/`, `collection.json`, and `aggregate.json`. Evidence manifests include file sizes, SHA-256 hashes, and a code/prepared-revision `run_key`; changed signatures stop a stale run from being silently skipped. Two validated versioned training checkpoints are retained per run. Model and dataset caches, atomic checkpoint overlap, and merged drafts need substantial free disk; stages print a preflight estimate and stop if it exceeds free space. Those estimates are coarse; the complete peak-disk accounting and optional Hub offload requested in the handout are not implemented (see audit). Ordinary Kaggle output persistence needs no Hugging Face token.

Local checks:

```bash
python -m unittest discover -s tests -v
python -c "from pa4.speculative import markov_test; print(markov_test(100000)['passed'])"
python kaggle/build_notebook.py
```

The `work/` directory contains the locally cloned official asset repository, the handout copy, and extracted reading notes. It is research input, not part of the code dataset package. The modules use PyTorch, Hugging Face Transformers/Datasets, and PEFT APIs; the official MQAR generator is dynamically loaded from the attached course repository. The HellaSwag prompt and character-normalization convention follows the [lm-evaluation-harness HellaSwag task](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/hellaswag). No student solution code was copied. The assignment permits coding assistance but prohibits generative AI report prose; write the PDF report and interpretation yourself.

## Local Kaggle status monitor

`monitor_kaggle.py` watches **saved notebook runs** for `mujtabayaseen/atml-pa-4` and shows a Windows popup on completion, error, or cancellation. Kaggle's official `kernels status` command reports the latest saved run; it cannot observe an interactive **Draft Session** or individual cell errors. The script never uploads results and never prints the API token. On your Windows computer, install the official CLI and start the monitor in a PowerShell window:

```powershell
python -m pip install kaggle
$secret = Read-Host -AsSecureString 'Paste Kaggle API token'
$env:KAGGLE_API_TOKEN = [System.Net.NetworkCredential]::new('', $secret).Password
python monitor_kaggle.py --kernel mujtabayaseen/atml-pa-4
```

Start it before a **Save & Run All** notebook version. If Kaggle returns 404 because no saved run exists yet, it waits for the first saved run. If the latest saved run has already completed, it waits for a new queued/running saved run. Use `python monitor_kaggle.py --once` to check status without waiting. Keep the PowerShell window open while monitoring. A notebook draft must be watched in the Kaggle browser until it is saved as a version.

## Error-triggered Codex repair agent

`auto_repair_kaggle.py` creates a **new private Kaggle input dataset and notebook** for a selected stage. It launches a saved version, polls its status, and invokes `codex exec -m gpt-6-sol -c model_reasoning_effort=low` **only after a Kaggle ERROR**. After a repair, local tests must pass before the script versions its private input dataset and starts another saved run. Retries are capped at two by default. It never passes the Kaggle token to Codex. Use this from a local PowerShell window with the Kaggle token set in `KAGGLE_API_TOKEN` (or let the script prompt for it):

```powershell
cd 'F:\Advanced Topics in Machine Learning\Assignment-4'
python auto_repair_kaggle.py --dry-run --stage prepare
python auto_repair_kaggle.py --stage prepare --max-repairs 2
```

The supervisor leaves the browser's existing Draft Session alone. It uses a separate private dataset `mujtabayaseen/atml-pa4-agent-inputs` and private notebooks named `atml-pa4-agent-...`. For later stages, pass `--previous-kernel mujtabayaseen/<last-successful-agent-notebook>`; the notebook discovers that attached output and restores validated evidence. A failed saved run may not expose its partial output; retries use the last **successful** output. If the repair changes `pa4` code, the next attempt starts clean rather than mixing results from different source revisions. The supervisor stops on the Task 2B human decision gate, cancellation, resource limits, or exhausted retries. `--stage all` is available but can exceed Kaggle's session and storage limits and cannot complete the human decision automatically. No real Kaggle auto-repair run has been executed here.
