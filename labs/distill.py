"""Two small distillation exercises for the MNIST flow model.

The teacher uses 16 guided Euler updates. The reflow model learns a new
velocity. The consistency model learns an endpoint with an exact boundary.
"""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import compression, images
from .boxoffice import write
from .practice import ROOT, save_weights


@torch.no_grad()
def trajectories(teacher, count=4096, steps=16, batch=64, seed=109):
    rng = torch.Generator().manual_seed(seed)
    labels = torch.randint(10, (count,), generator=rng)
    start = torch.randn(count, 1, 28, 28, generator=rng)
    parts = []
    for x, y in zip(start.split(batch), labels.split(batch), strict=True):
        states = images.flow_sample(teacher, x, y, steps=steps, strength=1.5, path=True)
        parts.append(states)
    return torch.cat(parts, dim=1), labels


def endpoint(model, x, t, labels):
    return x + images.expand(1 - t, x) * model(x, t, labels)


def train(
    kind, teacher, states, labels, *, steps=1500, seed=117, batch=32, device="cpu"
):
    if kind not in ("reflow", "consistency"):
        raise ValueError("Choose reflow or consistency.")
    net = copy.deepcopy(teacher).requires_grad_(True).train().to(device)
    average = copy.deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00025, weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed)
    n = states.size(0) - 1
    started = time.perf_counter()
    for i in range(steps):
        rows = torch.randint(len(labels), (batch,), generator=gen)
        y = labels[rows].to(device)
        if kind == "reflow":
            t = torch.rand(batch, generator=gen)
            x, target = images.layers.bridge(states[0, rows], states[-1, rows], t)
            pred = net(x.to(device), t.to(device), y)
            loss = (pred - target.to(device)).square().mean()
        else:
            j = torch.randint(n, (batch,), generator=gen)
            h = states[j, rows].to(device)
            later = states[j + 1, rows].to(device)
            with torch.no_grad():
                target = endpoint(average, later, ((j + 1) / n).to(device), y)
            pred = endpoint(net, h, (j / n).to(device), y)
            loss = (pred - target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for a, b in zip(average.parameters(), net.parameters(), strict=True):
                a.lerp_(b, 0.05)
        if (i + 1) % 250 == 0 or i + 1 == steps:
            print(kind, i + 1, loss.item(), time.perf_counter() - started, flush=True)
    return average


@torch.no_grad()
def generate(kind, model, start, labels, steps, seed=251):
    if steps < 1:
        raise ValueError("Use at least one evaluation.")
    if kind == "reflow":
        return images.flow_sample(model, start, labels, steps=steps)
    if kind == "teacher":
        return images.flow_sample(model, start, labels, steps=steps, strength=1.5)
    if kind != "consistency":
        raise ValueError("Unknown sampler.")
    rng = torch.Generator(device=start.device).manual_seed(seed)
    state = start
    for i in range(steps):
        t = start.new_full((len(start),), i / steps)
        estimate = endpoint(model, state, t, labels)
        if i + 1 < steps:
            u = (i + 1) / steps
            noise = torch.randn(start.shape, device=start.device, generator=rng)
            state = u * estimate + (1 - u) * noise
    return estimate


@torch.no_grad()
def evaluate(kind, net, reader, folder, count=200):
    labels = torch.arange(count) % 10
    z = torch.randn(count, 1, 28, 28, generator=torch.Generator().manual_seed(15))
    rows = []
    samples = {}
    for steps in [1, 2, 4, 16, 50] if kind == "teacher" else [1, 2, 4]:
        tic = time.perf_counter()
        out = generate(kind, net, z, labels, steps)
        elapsed = time.perf_counter() - tic
        fraction = compression.read(reader, out, labels)
        rows.append(
            {
                "model": kind,
                "steps": steps,
                "evaluations": steps * (2 if kind == "teacher" else 1),
                "seconds": round(elapsed, 4),
                "requested": fraction,
            }
        )
        samples[f"n{steps}"] = out[:10].numpy()
    np.savez_compressed(folder / f"{kind}_examples.npz", **samples)
    write(rows, folder / f"{kind}.csv")
    print(rows, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["paths", "teacher", "reflow", "consistency"])
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "distill")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "paths.pt"
    teacher = images.reference("flow")
    if args.kind == "paths":
        if cache.exists():
            raise FileExistsError(cache)
        states, labels = trajectories(teacher)
        torch.save((states, labels), cache)
        return
    if (args.out / f"{args.kind}.csv").exists():
        raise FileExistsError("Choose a new destination.")
    if args.kind == "teacher":
        net = teacher
    else:
        states, labels = torch.load(cache, map_location="cpu", weights_only=True)
        net = train(
            args.kind, teacher, states, labels, steps=args.steps, device=args.device
        ).cpu()
        save_weights(net, args.out / f"digit_{args.kind}.npz")
    evaluate(args.kind, net, compression.reader(), args.out)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
