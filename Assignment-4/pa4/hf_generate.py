"""Seed Hugging Face generation without passing unsupported `generator` kwargs."""
from __future__ import annotations

import torch


def seeded_generate(model, seed: int, *args, **kwargs):
    """Run one generation with isolated CPU/CUDA RNG state and a fixed seed."""
    if "generator" in kwargs:
        raise ValueError("Pass a seed, not a generator keyword, to seeded_generate")
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        return model.generate(*args, **kwargs)
