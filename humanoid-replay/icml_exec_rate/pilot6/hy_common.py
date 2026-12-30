"""Shared HY-Motion helpers for alignment: load the pipeline, LoRA on its linear layers, batch text encodings."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path('/data/private/user8/opensource/borderline')
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))  # borderline.manifest
from borderline.paths import HYMOTION_ROOT as HY  # noqa: E402
CKPT = HY / "ckpts/tencent/HY-Motion-1.0"
LORA_TARGETS = ("motion_qkv", "motion_out_proj", "text_qkv", "text_out_proj", "linear1", "linear2")


def load_pipeline(device: torch.device, text_encoder: bool = False):
    os.chdir(HY)
    sys.path.insert(0, str(HY))
    os.environ.setdefault("USE_HF_MODELS", "0")
    from hymotion.utils.loaders import load_object

    cfg = yaml.load(open(CKPT / "config.yml"), Loader=yaml.FullLoader)
    pipe = load_object(cfg["train_pipeline"], cfg["train_pipeline_args"], network_module=cfg["network_module"],
                       network_module_args=cfg["network_module_args"])
    pipe.load_in_demo(str(CKPT / "latest.ckpt"), build_text_encoder=False)
    pipe.to(device)
    if text_encoder:
        pipe.load_in_demo("", build_text_encoder=True, allow_empty_ckpt=True)
    pipe.eval()
    return pipe


class LoRALinear(torch.nn.Module):
    """y = W x + (alpha / r) B A x; B starts at zero so the wrapped model equals the base model."""

    enabled = True  # class-wide switch: False gives the frozen reference model

    def __init__(self, base: torch.nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.A = torch.nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / np.sqrt(base.in_features))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        y = self.base(x)
        if LoRALinear.enabled:
            y = y + (x.to(self.A.dtype) @ self.A.T @ self.B.T).to(y.dtype) * self.scale
        return y


def add_lora(net: torch.nn.Module, r: int = 16, alpha: float = 16.0) -> list[str]:
    for p in net.parameters():
        p.requires_grad_(False)
    names = []
    for name, mod in list(net.named_modules()):
        for child, sub in list(mod.named_children()):
            if isinstance(sub, torch.nn.Linear) and child in LORA_TARGETS:
                setattr(mod, child, LoRALinear(sub, r, alpha))
                names.append(f"{name}.{child}")
    return names


def lora_state(net: torch.nn.Module) -> dict:
    return {k: v.detach().cpu() for k, v in net.state_dict().items() if k.endswith(".A") or k.endswith(".B")}


def load_lora(net: torch.nn.Module, path: Path, r: int = 16, alpha: float = 16.0) -> None:
    """Exactly the adapter keys and shapes of add_lora(r) must be present (PRUNE_REPORT P2-3)."""
    add_lora(net, r, alpha)
    state = torch.load(path, map_location="cpu")
    expected = {k: v.shape for k, v in net.state_dict().items() if k.endswith(".A") or k.endswith(".B")}
    missing, unexpected = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
    if missing or unexpected:
        raise KeyError(f"{path}: LoRA keys differ: {len(missing)} missing (e.g. {missing[:2]}), {len(unexpected)} unexpected")
    bad = [k for k in expected if tuple(state[k].shape) != tuple(expected[k])]
    if bad:
        raise ValueError(f"{path}: LoRA shapes differ for {len(bad)} tensors, e.g. {bad[0]}")
    net.load_state_dict(state, strict=False)


def text_batch(encs: list[dict], device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """encs: [{'vtxt': (1, 1, 768) or (1, 768), 'ctxt': (1, n, 4096)}] -> vtxt (B, 1, 768), ctxt (B, N, 4096), mask (B, N)."""
    n = max(e["ctxt"].shape[1] for e in encs)
    ctxt = torch.zeros(len(encs), n, encs[0]["ctxt"].shape[-1])
    mask = torch.zeros(len(encs), n, dtype=torch.bool)
    for i, e in enumerate(encs):
        k = e["ctxt"].shape[1]
        ctxt[i, :k] = torch.from_numpy(e["ctxt"][0].astype(np.float32))
        mask[i, :k] = True
    vtxt = torch.stack([torch.from_numpy(e["vtxt"].astype(np.float32).reshape(1, -1)) for e in encs])
    return vtxt.to(device), ctxt.to(device), mask.to(device)
