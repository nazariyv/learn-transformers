"""Adapt the scene model to a new paper colour using low-rank attention updates."""

import argparse
import copy
from pathlib import Path

import torch
from torch import nn

from . import canvas, scenes
from .boxoffice import LowRank
from .practice import ROOT, save_weights, seeded

PAPER = (0.80, 0.78, 0.69)


def adapt(model, rank=4, seed=66, *, wide=False):
    net = copy.deepcopy(model).requires_grad_(False)
    with seeded(seed):
        for block in net.blocks:
            for name in ("query", "key", "value", "out"):
                layer = getattr(block.attn, name)
                setattr(block.attn, name, LowRank(layer, rank=rank, alpha=2 * rank))
        if wide:
            for block in net.blocks:
                for index in (0, 2):
                    block.mlp[index] = LowRank(block.mlp[index], rank, 2 * rank)
            net.image = LowRank(net.image, rank, 2 * rank)
            net.head = LowRank(net.head, rank, 2 * rank)
    return net


def merge(net):
    clean = copy.deepcopy(net)
    for name, layer in list(clean.named_modules()):
        if isinstance(layer, LowRank):
            clean.set_submodule(name, layer.merged())
    return clean.eval().requires_grad_(False)


def new_scene(requests, rng):
    rgb = scenes.render(requests, scenes.nuisance(len(requests), rng))
    old = rgb.new_tensor(scenes.BACKGROUND)[None, :, None, None]
    new = rgb.new_tensor(PAPER)[None, :, None, None]
    return torch.where((rgb == old).all(1, keepdim=True), new, rgb)


def fit(model, *, steps=600, batch=32, seed=66, wide=False):
    net = adapt(model, seed=seed, wide=wide).train()
    params = [p for p in net.parameters() if p.requires_grad]
    print("Trainable", sum(p.numel() for p in params))
    optimizer = torch.optim.AdamW(params, lr=0.002, weight_decay=0.0)
    rng = torch.Generator().manual_seed(seed + 1)
    data = scenes.captions("train") * 3
    ids = scenes.ids(data)
    codes = scenes.encode(new_scene(data, rng))
    device = next(model.parameters()).device
    for i in range(steps):
        idx = torch.randint(len(codes), (batch,), generator=rng)
        z = torch.randn(codes[idx].shape, generator=rng)
        t = torch.rand(batch, generator=rng)
        loss = canvas.objective(
            net, codes[idx].to(device), ids[idx].to(device), z.to(device), t.to(device)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if (i + 1) % 100 == 0:
            print(i + 1, loss.item(), flush=True)
    return net.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "paper.npz")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    trained = fit(canvas.reference().to(args.device), wide=args.wide, steps=args.steps)
    save_weights(merge(trained), args.out)
