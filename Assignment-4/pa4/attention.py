"""Exact causal attention references and operator measurements."""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F


def dense(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """B,H,L,D tensors, stable FP32 softmax, original output dtype."""
    length = q.shape[-2]
    scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
    mask = torch.ones((length, length), device=q.device, dtype=torch.bool).tril()
    scores = scores.masked_fill(~mask, -torch.inf)
    return (scores.softmax(-1) @ v.float()).to(q.dtype)


def tiled(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
          query_tile: int = 64, key_tile: int = 64) -> torch.Tensor:
    """Online softmax, O(query_tile*key_tile) score tiles.

    Autograd retains Python intermediates; this is a numerical reference rather
    than a fused FlashAttention implementation.
    """
    length, d = q.shape[-2:]
    blocks = []
    for qs in range(0, length, query_tile):
        qe = min(qs + query_tile, length)
        qpart = q[..., qs:qe, :].float()
        shape = (*qpart.shape[:-1], 1)
        m = torch.full(shape, -torch.inf, device=q.device)
        norm = torch.zeros(shape, device=q.device)
        acc = torch.zeros_like(qpart)
        for ks in range(0, qe, key_tile):
            ke = min(ks + key_tile, length)
            s = qpart @ k[..., ks:ke, :].float().transpose(-1, -2) / math.sqrt(d)
            causal = (torch.arange(qs, qe, device=q.device)[:, None]
                      >= torch.arange(ks, ke, device=q.device)[None, :])
            s = s.masked_fill(~causal, -torch.inf)
            new_m = torch.maximum(m, s.amax(dim=-1, keepdim=True))
            exp_old = torch.exp(m - new_m)
            p = torch.exp(s - new_m)
            norm = exp_old * norm + p.sum(dim=-1, keepdim=True)
            acc = exp_old * acc + p @ v[..., ks:ke, :].float()
            m = new_m
        blocks.append((acc / norm).to(q.dtype))
    return torch.cat(blocks, dim=-2)


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def numerical_check(device: str = "cpu") -> dict:
    torch.manual_seed(6304)
    q, k, v = [torch.randn(2, 4, 17, 8, device=device, requires_grad=True)
               for _ in range(3)]
    outputs = {}
    gradients = {}
    for name, fn in [("dense", dense), ("tiled", tiled), ("sdpa", sdpa)]:
        inputs = [x.detach().clone().requires_grad_() for x in (q, k, v)]
        out = fn(*inputs)
        out.square().sum().backward()
        outputs[name] = out.detach()
        gradients[name] = [x.grad.detach() for x in inputs]
    result = {}
    for name in ("tiled", "sdpa"):
        result[name] = {"output_max_abs": (outputs[name]-outputs["dense"]).abs().max().item(),
                        "gradient_max_abs": max((a-b).abs().max().item()
                           for a,b in zip(gradients[name], gradients["dense"]))}
    changed = k.detach().clone()
    changed[..., -1, :] += 100
    result["causal_future_max_abs"] = (dense(q.detach(), changed, v.detach())[..., :-1, :]
        - outputs["dense"][..., :-1, :]).abs().max().item()
    extreme_dense=dense(q.detach()*50,k.detach()*50,v.detach())
    extreme_tiled=tiled(q.detach()*50,k.detach()*50,v.detach(),5,7)
    result["extreme_score_max_abs"]=(extreme_tiled-extreme_dense).abs().max().item()
    if not torch.isfinite(extreme_tiled).all():raise FloatingPointError("Tiled attention failed extreme-score test")
    return result


def benchmark(device: str = "cuda", lengths=(256,512,1024,2048,4096,8192),
              warmups: int = 10, repetitions: int = 10) -> list[dict]:
    if not torch.cuda.is_available() and device.startswith("cuda"):
        raise RuntimeError("The prescribed PA4 attention benchmark requires a CUDA GPU")
    rows = []
    for length in lengths:
        for dtype in (torch.float16, torch.float32):
            for name, fn in (("dense",dense),("tiled",tiled),("sdpa",sdpa)):
                if name=="tiled":fn=lambda q,k,v:tiled(q,k,v,256,256)
                row = {"length": length, "dtype": str(dtype), "operator": name,
                       "warmups": warmups, "repetitions": repetitions,
                       "backend": "explicit_python" if name != "sdpa" else None}
                try:
                    q,k,v = [torch.randn(2,4,length,64,device=device,dtype=dtype,requires_grad=True)
                             for _ in range(3)]
                    if name=="sdpa":
                        from torch.nn.attention import SDPBackend,sdpa_kernel
                        failures=[];backend=None
                        for candidate in (SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION,SDPBackend.MATH):
                            try:
                                with sdpa_kernel(candidate):
                                    with torch.no_grad():fn(q,k,v)
                                torch.cuda.synchronize()
                                backend=candidate;break
                            except RuntimeError as exc:failures.append({"backend":str(candidate),"error":str(exc)[:200]})
                        if backend is None:raise RuntimeError(f"No supported SDPA backend: {failures}")
                        row["backend"]=str(backend)
                        row["unsupported_backends"]=failures
                    from contextlib import nullcontext
                    context=sdpa_kernel(backend) if name=="sdpa" else nullcontext()
                    with context:
                        for _ in range(warmups):
                            with torch.no_grad(): fn(q,k,v)
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        values = []
                        for rep in range(repetitions):
                            start = time.perf_counter()
                            with torch.no_grad(): fn(q,k,v)
                            torch.cuda.synchronize()
                            values.append((time.perf_counter()-start)*1000)
                            print(f"attention {name} {length} {dtype} {rep+1}/{repetitions}",flush=True)
                        if length <= 1024:
                            for _ in range(warmups):
                                fn(q,k,v).square().mean().backward()
                                for x in (q,k,v):x.grad=None
                            torch.cuda.synchronize()
                            backward_times=[]
                            for rep in range(repetitions):
                                start = time.perf_counter()
                                fn(q,k,v).square().mean().backward()
                                torch.cuda.synchronize()
                                backward_times.append((time.perf_counter()-start)*1000)
                                for x in (q,k,v):x.grad=None
                            row["forward_backward_ms"] = backward_times
                            reference_inputs=[x.detach().float().requires_grad_() for x in (q,k,v)]
                            reference=dense(*reference_inputs)
                            reference.square().mean().backward()
                            candidate=fn(q,k,v)
                            candidate.float().square().mean().backward()
                            row["output_max_abs_vs_fp32"]=(candidate.float()-reference.detach()).abs().max().item()
                            row["gradient_max_abs_vs_fp32"]=max(
                                (x.grad.float()-ref.grad).abs().max().item()
                                for x,ref in zip((q,k,v),reference_inputs))
                            for x in (q,k,v):x.grad=None
                        else:
                            row["backward_status"]="not_run_memory_feasibility_gate"
                    row["forward_ms"] = values
                    row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                    row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
                    del q,k,v
                except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
                    row["status"] = "OOM" if "out of memory" in str(exc).lower() else "unsupported"
                    row["error"] = str(exc)[:500]
                    torch.cuda.empty_cache()
                rows.append(row)
    return rows
