import unittest
import os
from types import SimpleNamespace
from unittest.mock import patch

from monitor_kaggle import parse_status, fetch_status, watch


class KaggleMonitor(unittest.TestCase):
    def test_official_cli_status_shape(self):
        self.assertEqual(parse_status('mujtabayaseen/atml-pa-4 has status "KernelWorkerStatus.COMPLETE"'),
                         "COMPLETE")
        self.assertEqual(parse_status('KernelWorkerStatus.CANCEL_ACKNOWLEDGED'),
                         "CANCEL_ACKNOWLEDGED")
        with self.assertRaises(ValueError):
            parse_status("status unavailable")

    def test_cli_error_is_diagnostic_and_redacts_token(self):
        secret = "KGAT_testsecret123"
        result = SimpleNamespace(returncode=1, stdout="", stderr=f"HTTP 404 for {secret}: run not found")
        with patch.dict(os.environ, {"KAGGLE_API_TOKEN": secret}), patch("subprocess.run", return_value=result):
            with self.assertRaises(RuntimeError) as error:
                fetch_status("mujtabayaseen/atml-pa-4")
        self.assertIn("run not found", str(error.exception))
        self.assertNotIn(secret, str(error.exception))

    def test_no_saved_run_waits(self):
        result = SimpleNamespace(returncode=1, stdout="", stderr="404 Client Error: Not Found for url: https://api.kaggle.com/example")
        with patch("subprocess.run", return_value=result):
            self.assertEqual(fetch_status("mujtabayaseen/atml-pa-4"), "NOT_FOUND")

    def test_continuous_monitor_alerts_on_each_terminal_transition(self):
        states = iter(("NOT_FOUND", "QUEUED", "COMPLETE", "QUEUED", "ERROR"))
        with patch("monitor_kaggle.fetch_status", side_effect=lambda _: next(states)), \
             patch("monitor_kaggle.time.sleep", side_effect=[None, None, None, None, KeyboardInterrupt]), \
             patch("monitor_kaggle.notify") as alert:
            with self.assertRaises(KeyboardInterrupt):
                watch("mujtabayaseen/atml-pa-4", 10, False)
        self.assertEqual(alert.call_count, 2)


if __name__ == "__main__":
    unittest.main()
