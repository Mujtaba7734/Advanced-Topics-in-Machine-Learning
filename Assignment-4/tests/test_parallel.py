import os
import io
import json
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from parallel_pa4 import split_jobs, visible_gpus, run_parallel_stage, _launch, _check_existing_signature


class ParallelScheduling(unittest.TestCase):
    def test_notebook_bootstrap_selects_zipped_scheduler_over_prior_runtime(self):
        import nbformat
        root = Path(__file__).resolve().parents[1]
        notebook = nbformat.read(root / "kaggle" / "PA4_Run.ipynb", as_version=4)
        bootstrap = notebook.cells[2].source.split("_found_assets =", 1)[0]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            inputs = base / "input"
            inputs.mkdir()
            old_core = inputs / "prior" / "pa4" / "_runtime_code" / "pa4" / "core.py"
            old_core.parent.mkdir(parents=True)
            old_core.write_text("# prior runtime\n", encoding="utf-8")
            archive = inputs / "code" / "Assignment-4-code.zip"
            archive.parent.mkdir()
            with zipfile.ZipFile(archive, "w") as code_zip:
                code_zip.writestr("Assignment-4/parallel_pa4.py", "# scheduler\n")
                code_zip.writestr("Assignment-4/pa4/core.py", "# code\n")
            work = base / "working"
            work.mkdir()
            namespace = {"PREVIOUS_OUTPUT": "AUTO"}
            with patch.dict(os.environ, {"PA4_INPUT_ROOT": str(inputs), "PA4_WORK_ROOT": str(work)}), \
                 patch("pathlib.Path.cwd", return_value=base):
                exec(bootstrap, namespace)
            self.assertEqual(namespace["_code"], work / "pa4_code_input" / "Assignment-4")

    def test_notebook_preserves_saved_streams_and_intervention(self):
        import hashlib
        import shutil
        import nbformat
        root = Path(__file__).resolve().parents[1]
        notebook = nbformat.read(root / "kaggle" / "PA4_Run.ipynb", as_version=4)
        restore_code = notebook.cells[2].source.split("ctx = setup(STAGE, RUN_IDS, PREVIOUS_OUTPUT)", 1)[1]
        names = (
            "prepared_assets/data/mqar/mqar_development.jsonl.gz",
            "prepared_assets/data/mqar/mqar_test.jsonl.gz",
            "prepared_assets/data/kv_retrieval/kv_retrieval_cases.jsonl.gz",
            "intervention_decision.json",
        )
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            prior, output = base / "prior", base / "output"
            for name in names:
                source = prior / name
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_bytes(name.encode())
            exec(restore_code, {"ctx": SimpleNamespace(previous=prior, output=output),
                                "hashlib": hashlib, "shutil": shutil})
            for name in names:
                self.assertEqual((output / name).read_bytes(), (prior / name).read_bytes())

    def test_partition_is_disjoint_and_complete(self):
        jobs = list(range(17))
        first, second = split_jobs(jobs)
        self.assertEqual(first, jobs[::2])
        self.assertEqual(second, jobs[1::2])
        self.assertEqual(sorted(first + second), jobs)

    def test_respects_existing_visible_device_mapping(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-a,GPU-b"}):
            self.assertEqual(visible_gpus(), ("GPU-a", "GPU-b"))

    def test_task1_calibration_runs_once_before_disjoint_workers(self):
        ctx = SimpleNamespace(stage="task1_compress", run_ids=None, gpus=2,
                              assets=Path("assets"), output=Path("output"), code=Path("code"))
        with patch("pa4.runner.run_stage") as serial, patch("parallel_pa4._launch") as launch:
            run_parallel_stage(ctx, "task1_compress")
        self.assertEqual(serial.call_count, 1)
        self.assertEqual(serial.call_args.args[1], "task1_compress")
        self.assertIsNone(ctx.run_ids)
        first, second = launch.call_args.args[2]
        from pa4.task1 import CONDITIONS
        self.assertEqual(sorted(first + second), sorted(CONDITIONS[1:]))

    def test_task3_distillation_splits_four_runs(self):
        ctx = SimpleNamespace(stage="task3_distill", run_ids=None, gpus=2,
                              assets=Path("assets"), output=Path("output"), code=Path("code"))
        with patch("pa4.runner.run_stage") as serial, patch("parallel_pa4._launch") as launch:
            run_parallel_stage(ctx, "task3_distill")
        serial.assert_not_called()
        first, second = launch.call_args.args[2]
        self.assertEqual((len(first), len(second)), (2, 2))

    def test_workers_receive_distinct_isolated_gpu_devices(self):
        class FinishedProcess:
            def __init__(self):
                self.stdout = io.StringIO("")
            def wait(self):
                return 0
        ctx = SimpleNamespace(assets=Path("assets"), output=Path("output"), code=Path("code"))
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-a,GPU-b"}), \
             patch("parallel_pa4.subprocess.Popen", side_effect=lambda *a, **k: FinishedProcess()) as popen:
            _launch(ctx, "task1_compress", (["p1_mag_25"], ["p1_mag_50"]))
        self.assertEqual([call.kwargs["env"]["CUDA_VISIBLE_DEVICES"] for call in popen.call_args_list],
                         ["GPU-a", "GPU-b"])

    def test_refuses_mixed_prior_evidence_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            marker = output / "evidence" / "task2b_train" / "run.json"
            marker.parent.mkdir(parents=True)
            marker.write_text(json.dumps({"source_signature": "old"}))
            with patch("pa4.core.source_signature", return_value="new"):
                with self.assertRaisesRegex(RuntimeError, "original runtime package"):
                    _check_existing_signature(SimpleNamespace(output=output))


if __name__ == "__main__":
    unittest.main()
