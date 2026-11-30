import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from auto_repair_kaggle import make_notebook, repair_decision, publish_inputs


class AutoRepair(unittest.TestCase):
    def test_model_is_selected_only_for_bounded_errors(self):
        self.assertEqual(repair_decision("RUNNING", "", 0, 2), "stop")
        self.assertEqual(repair_decision("COMPLETE", "", 0, 2), "complete")
        self.assertEqual(repair_decision("ERROR", "traceback", 0, 2), "repair")
        self.assertEqual(repair_decision("ERROR", "intervention decision pending", 0, 2), "stop")
        self.assertEqual(repair_decision("ERROR", "time limit exceeded", 0, 2), "stop")
        self.assertEqual(repair_decision("ERROR", "traceback", 2, 2), "stop")

    def test_private_notebook_with_auto_restore(self):
        root = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            folder, kernel = make_notebook(Path(tmp), "prepare", None,
                                           "mujtabayaseen/previous-pa4", 0)
            notebook = json.loads((folder / "PA4_Run.ipynb").read_text(encoding="utf-8"))
            metadata = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
            self.assertIn("PREVIOUS_OUTPUT = 'AUTO'", "".join(notebook["cells"][0]["source"]))
            self.assertEqual(metadata["kernel_sources"], ["mujtabayaseen/previous-pa4"])
            self.assertTrue(metadata["is_private"])
            prepare_cell = next(notebook["cells"][i + 1] for i, cell in enumerate(notebook["cells"][:-1])
                                if cell["cell_type"] == "markdown" and "".join(cell["source"]).strip() == "## prepare")
            self.assertIn("run_stage(ctx, 'prepare')", "".join(prepare_cell["source"]))

    def test_first_dataset_publish_lists_before_creating(self):
        calls=[]
        def fake_kaggle(args, env, **kwargs):
            calls.append(args[:2])
            if args[:2]==["datasets","list"]:return 0,"[]"
            if args[:2]==["datasets","create"]:return 0,"created"
            if args[:2]==["datasets","status"]:return 0,'{"status":"ready"}'
            self.fail(args)
        with patch("auto_repair_kaggle.kaggle", side_effect=fake_kaggle):
            publish_inputs(Path("unused"),{},0)
        self.assertEqual(calls,[["datasets","list"],["datasets","create"],["datasets","status"]])


if __name__ == "__main__":
    unittest.main()
