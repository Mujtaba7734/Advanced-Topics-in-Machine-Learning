import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from pa4.hf_generate import seeded_generate
from pa4.runner import patch_prefix_generator


class GenerationCompatibility(unittest.TestCase):
    def test_seeded_generate_repeats_and_restores_rng(self):
        class Model:
            def generate(self, **kwargs):
                self.kwargs = kwargs
                return torch.rand(5)

        model = Model()
        torch.manual_seed(17)
        before = torch.random.get_rng_state().clone()
        a = seeded_generate(model, 6304, max_new_tokens=5)
        b = seeded_generate(model, 6304, max_new_tokens=5)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(model.kwargs, {"max_new_tokens": 5})

    def test_official_generator_patch_is_exact_and_idempotent(self):
        official = Path(__file__).resolve().parents[1] / "work/atml-pa4-datasets/scripts/setup_data.py"
        if not official.is_file():
            self.skipTest("Official source not present locally")
        temp_root = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
            target = Path(tmp) / "scripts/setup_data.py"
            target.parent.mkdir()
            shutil.copy2(official, target)
            self.assertTrue(patch_prefix_generator(Path(tmp)))
            self.assertFalse(patch_prefix_generator(Path(tmp)))
            source = target.read_text(encoding="utf-8")
            self.assertIn("torch.manual_seed(6304+10007*j+", source)
            self.assertNotIn("generator=gen,pad_token_id=", source)


if __name__ == "__main__":
    unittest.main()
