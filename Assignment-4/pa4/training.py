"""Atomic, deterministic optimizer-step checkpoint and recovery helpers."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch


def rng_state():
    return {"python":random.getstate(),"numpy":np.random.get_state(),
            "torch":torch.get_rng_state(),
            "cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_torch_save(path:Path,payload:dict):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f".{os.getpid()}.tmp")
    try:
        torch.save(payload,temporary)
        with temporary.open("r+b") as stream: os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path,model,optimizer,scheduler,scaler,step,data_position,tokens=0,extra=None):
    atomic_torch_save(path,{"model":model.state_dict(),"optimizer":optimizer.state_dict(),
        "scheduler":scheduler.state_dict() if scheduler else None,
        "scaler":scaler.state_dict() if scaler else None,"rng":rng_state(),
        "step":step,"data_position":data_position,"tokens":tokens,"extra":extra})


def restore_checkpoint(path,model,optimizer,scheduler=None,scaler=None):
    state=torch.load(path,map_location="cpu",weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if scheduler and state["scheduler"] is not None:scheduler.load_state_dict(state["scheduler"])
    if scaler and state["scaler"] is not None:scaler.load_state_dict(state["scaler"])
    set_rng_state(state["rng"])
    return state["step"],state["data_position"],state["tokens"]
