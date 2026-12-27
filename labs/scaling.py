"""Stage 4. Grouping runs, forecasting and a width-transfer experiment."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import runs
from .practice import ROOT, seeded

BASE = 32
MLP_WIDTHS = (32, 128, 512)
RATES = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)


def landscape(field="val"):
    """One entry per budget, width and seed. Treat missing or repeated trials as errors."""
    index = {}
    for r in runs.records("scale"):
        key = r["budget"], r["width"], r["seed"]
        if key in index:
            raise ValueError(f"Repeated run {key}")
        index[key] = r[field]
    return np.array(
        [
            [[index[b, w, s] for s in runs.SEEDS] for w in runs.WIDTHS]
            for b in runs.BUDGETS
        ]
    )


def power_fit(cost, loss, floor=0.0):
    """Least squares in log excess loss. Return amplitude and positive decay exponent."""
    cost = np.asarray(cost, dtype=float)
    excess = np.asarray(loss, dtype=float) - floor
    if np.any(cost <= 0) or np.any(excess <= 0) or np.ptp(cost) == 0:
        raise ValueError("Need distinct positive costs and losses above the floor.")
    slope, intercept = np.polyfit(np.log(cost), np.log(excess), 1)
    return np.exp(intercept), -slope


class FixedContext(nn.Module):
    """Predict one character from the preceding four. Two hidden layers, no biases."""

    def __init__(self, width, transfer, base=BASE):
        super().__init__()
        self.first = nn.Linear(4 * 65, width, bias=False)
        self.hidden = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, 65, bias=False)
        self.mult = width / base if transfer else 1.0
        # Each one-hot block contributes one active entry to the first layer.
        nn.init.normal_(self.first.weight, std=1 / 2)
        nn.init.normal_(self.hidden.weight, std=1 / width**0.5)
        nn.init.normal_(self.out.weight, std=1 / (base if transfer else width) ** 0.5)

    def features(self, ids):
        x = F.one_hot(ids, 65).float().flatten(1)
        return self.hidden(F.relu(self.first(x)))

    def forward(self, ids):
        return self.out(F.relu(self.features(ids))) / self.mult

    def optimizer(self, lr):
        return torch.optim.Adam(
            [
                {"params": [self.first.weight, self.out.weight]},
                {"params": [self.hidden.weight], "lr": lr / self.mult},
            ],
            lr=lr,
            eps=1e-8,
            betas=(0.9, 0.95),
        )


def width_run(width, transfer, lr, seed, steps=180):
    if steps < 1:
        raise ValueError("At least one update is needed to measure movement.")
    train, val = runs.corpus()
    rng = torch.Generator().manual_seed(seed + 9)
    fixed = torch.Generator().manual_seed(100)
    xval, yval = runs.batch(val, fixed, size=2048, length=4)
    with seeded(seed):
        model = FixedContext(width, transfer)
    opt = model.optimizer(lr)
    with torch.no_grad():
        initial = model.features(xval[:256])
    motion = 0.0
    for i in range(steps):
        x, y = runs.batch(train, rng, size=128, length=4)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y[:, -1]).backward()
        opt.step()
        if i == 0:
            with torch.no_grad():
                change = model.features(xval[:256]) - initial
                motion = change.square().mean().sqrt().item()
    with torch.no_grad():
        loss = F.cross_entropy(model(xval), yval[:, -1])
    return {
        "regime": "muP" if transfer else "standard",
        "width": width,
        "lr": lr,
        "seed": seed,
        "steps": steps,
        "motion": round(motion, 7),
        "val": round(loss.item(), 6),
    }


def sweep(output, seeds=runs.SEEDS):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="") as f:
        writer = None
        for seed in seeds:
            for transfer in (False, True):
                for w in MLP_WIDTHS:
                    for lr in RATES:
                        row = width_run(w, transfer, lr, seed)
                        if writer is None:
                            writer = csv.DictWriter(
                                f, fieldnames=list(row), lineterminator="\n"
                            )
                            writer.writeheader()
                        writer.writerow(row)
                        f.flush()
                    print(seed, row["regime"], w, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "width.csv")
    parser.add_argument("--seeds", type=int, nargs="+", default=runs.SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    sweep(args.out, args.seeds)
