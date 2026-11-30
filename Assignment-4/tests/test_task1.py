import unittest
import torch

from pa4.task1 import CONDITIONS,apply_condition


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj=torch.nn.Linear(8,8,bias=False)
        self.k_proj=torch.nn.Linear(8,8,bias=False)


class Task1(unittest.TestCase):
    def test_condition_count_and_budgets(self):
        self.assertEqual(len(CONDITIONS),18)
        for condition in ("baseline","p1_mag_50","p2_wanda_50","p3_adaptive_50",
                          "q1_int4","q2_awq_int4","q3_mixed_int4budget","p2_wanda_2of4"):
            model=Tiny()
            cal={"norm":{n:torch.ones(8) for n in ("q_proj","k_proj")},
                 "samples":{n:torch.randn(8,8) for n in ("q_proj","k_proj")}}
            result=apply_condition(model,condition,cal)
            self.assertGreater(result["packed_model_bytes"],0)
            if condition.startswith("q3"):
                self.assertLessEqual(result["packed_model_bytes"],result["budget_bytes"])


if __name__=="__main__":unittest.main()
