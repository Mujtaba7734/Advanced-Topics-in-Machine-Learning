import json
import tempfile
import unittest
from pathlib import Path

from pa4.aggregate import aggregate


class AggregateRerun(unittest.TestCase):
    def test_collect_ignores_derived_case_files_on_rerun(self):
        kaggle_working = Path("/kaggle/working")
        temp_root = kaggle_working if kaggle_working.is_dir() else Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
            root = Path(tmp)
            (root / "task2c").mkdir()
            (root / "task1").mkdir()
            quality = {"wikitext": {"perplexity": 2.0}, "c4": {"perplexity": 2.5},
                       "hellaswag": {"accuracy": 0.5, "accuracy_norm": 0.6, "count": 1,
                                     "examples": [{"order": 0, "label": 1, "scores": [0, 1, 0, 0],
                                                   "source_row_index": 2, "acc": 1, "acc_norm": 1}]}}
            (root / "task1" / "baseline.json").write_text(json.dumps({
                "condition": "baseline", "quality": quality,
                "details": {"packed_model_bytes": 1024}}), encoding="utf-8")
            mqar_run = root / "mqar" / "mqar_dense_k4_near_seed6304"
            mqar_run.mkdir(parents=True)
            regime = {"distance_bins": {"[0,32)": {"correct": 1, "total": 2}}}
            (mqar_run / "final_test.json").write_text(json.dumps({"metrics": {
                "near": regime, "far": regime, "mixed": regime,
                "dense_test_time_window_mask": {"near": regime, "far": regime, "mixed": regime}}}),
                encoding="utf-8")
            case = {"id": "case0", "policy": "fp16_full", "correct": True,
                    "packed_bytes": 128, "decode_seconds": 0.1, "gold": "A", "answer": "A"}
            (root / "task2c" / "case0_fp16_full.json").write_text(json.dumps(case), encoding="utf-8")
            (root / "task2c" / "packed_benchmarks.json").write_text(json.dumps([{"length": 64}]), encoding="utf-8")
            first = aggregate(root)
            second = aggregate(root)
            self.assertEqual(first, second)
            self.assertEqual(second["task2c"]["policies"]["fp16_full"]["prompts"], 1)
            self.assertTrue((root / "task2c" / "qualitative_fixed_first30.json").is_file())
            self.assertTrue((root / "task1" / "quality_vs_bytes.png").is_file())
            self.assertTrue((root / "mqar" / "distance_by_load.png").is_file())


if __name__ == "__main__":
    unittest.main()
