"""Local diagnostic runs for the PA4 report. Run from the Assignment-4 directory."""
from pathlib import Path
import json
import statistics
import time

import torch
from pa4.spec_model import generate
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
from test_spec_model import FakeCache, FakeModel


class TokenCache(FakeCache):
    def __init__(self):
        super().__init__()
        self.tokens = []

    def crop(self, n):
        super().crop(n)
        del self.tokens[n:]


class TracedModel(FakeModel):
    def forward(self, input_ids, past_key_values, **kwargs):
        past_key_values.tokens.extend(input_ids[0].tolist())
        return super().forward(input_ids, past_key_values, **kwargs)


def cache_tests():
    # The transition tables force each branch independently of sampling noise.
    cases = [
        ("replacement EOS", [2, 2, 2], [1, 1, 1], [2], True, False),
        ("accepted EOS", [2, 2, 2], [2, 2, 2], [2], False, False),
        ("bonus EOS", [1, 3, 2, 2], [1, 3, 2, 2], [1, 3, 2], False, True),
    ]
    records = []
    for name, target_map, draft_map, expected, rejected, bonus in cases:
        caches = []
        def factory(_):
            cache = TokenCache()
            caches.append(cache)
            return cache
        def model(mapping):
            return TracedModel(torch.eye(len(mapping))[mapping].tolist())
        target, draft = model(target_map), model(draft_map)
        result = generate(target, draft, [0], 2, 5, 6304, eos_id=2, cache_factory=factory)
        assert result["tokens"] == expected and result["eos"]
        assert all(c.tokens == [0] + expected for c in caches)
        assert result["rounds"][0]["rejected"] == rejected
        assert result["rounds"][0]["bonus"] == bonus
        records.append(dict(case=name, output=expected, caches=[c.tokens for c in caches]))
    return records


def selector_timing():
    torch.set_num_threads(1)
    torch.manual_seed(6304)
    q, k, v = torch.randn(3, 1, 4, 256, 32)
    future = torch.ones(256, 256, dtype=torch.bool).triu(1)
    def forward(select):
        scores = (q @ k.transpose(-2, -1) / 32**0.5).masked_fill(future, -torch.inf)
        if select:
            values, indices = scores.topk(64, dim=-1)
            scores = torch.full_like(scores, -torch.inf).scatter_(-1, indices, values)
        return scores.softmax(-1) @ v
    times = {"dense": [], "top64": []}
    for i in range(40):
        for select in ([False, True] if i % 2 == 0 else [True, False]):
            start = time.perf_counter()
            forward(select)
            if i >= 10:
                times["top64" if select else "dense"].append((time.perf_counter()-start)*1000)
    return dict(milliseconds=times, median_ms={k:statistics.median(v) for k,v in times.items()},
                torch=torch.__version__, threads=1, device="cpu", seed=6304)


if __name__ == "__main__":
    result = dict(cache_tests=cache_tests(), selector=selector_timing())
    Path("Report/evidence/source/local_cache_and_selector.json").write_text(json.dumps(result, indent=2))
    print(result["selector"]["median_ms"])

