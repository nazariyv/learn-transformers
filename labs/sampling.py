"""Replay the Stage 7 sampler comparison with shared starts and frozen networks."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from . import compression, images
from .boxoffice import write
from .practice import ROOT


def plan():
    for kind in ("ddpm", "ddim", "euler", "heun"):
        for steps in [64] if kind == "ddpm" else [4, 16, 32, 64]:
            sweep = steps == 32 and kind in ("ddim", "euler")
            for strength in [0.0, 1.0, 1.5, 2.5, 4.0] if sweep else [1.5]:
                yield kind, steps, strength


@torch.no_grad()
def study(folder, *, recompute=True):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    y = torch.arange(10).repeat(20)
    z = torch.randn(200, 1, 28, 28, generator=torch.Generator().manual_seed(707))
    reader = compression.reader()
    noise = images.reference("noise")
    flow = images.reference("flow")
    jump = partial(images.noise_step, recompute=recompute)
    rows = []
    bank = {}
    for kind, steps, strength in plan():
        if kind in ("ddpm", "ddim"):
            out = images.noise_sample(
                noise,
                z,
                y,
                steps=steps,
                strength=strength,
                eta=float(kind == "ddpm"),
                step_fn=jump,
            )
        else:
            out = images.flow_sample(
                flow, z, y, steps=steps, strength=strength, method=kind
            )
        r = compression.read(reader, out, y)
        u = out.clamp(-1, 1).reshape(20, 10, -1)
        v = u.var(dim=0, correction=0).mean().item()
        print(kind, steps, strength, r, v, flush=True)
        nfe = steps * (1 + (kind == "heun")) * (1 + (strength not in (0.0, 1.0)))
        rows.append(
            {
                "method": kind,
                "steps": steps,
                "strength": strength,
                "evaluations": nfe,
                "requested": r,
                "spread": v,
            }
        )
        bank[f"{kind}_{steps}_{strength}"] = out[:20].numpy()
    write(rows, folder / "sampling.csv")
    c = images.reference("colour")
    cz = torch.randn(20, 3, 32, 32, generator=torch.Generator().manual_seed(707))
    for strength in [1.0, 2.0, 3.0]:
        for eta in [0.0, 1.0]:
            out = images.noise_sample(
                c, cz, y[:20], steps=64, strength=strength, eta=eta, step_fn=jump
            )
            bank[f"colour_{strength}_{eta}"] = out.numpy()
    np.savez_compressed(folder / "samples.npz", **bank)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "samplers")
    parser.add_argument("--keep-original-noise", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    study(args.out, recompute=not args.keep_original_noise)
