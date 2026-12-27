"""Compare exact drawings, new drawings and new object pairs in Stage 7, Lesson 08."""

import argparse
from pathlib import Path

import torch

from . import canvas, scenes
from .boxoffice import write
from .practice import ROOT


@torch.no_grad()
def compare(model, sets):
    """Replay the same four batches of noise and times for each group and checkpoint."""
    codes = sets[0][0]
    rng = torch.Generator().manual_seed(144)
    total = torch.zeros(len(sets))
    for _ in range(4):
        noise = torch.randn(codes.shape, generator=rng)
        t = torch.rand(len(codes), generator=rng)
        for j, (clean, words) in enumerate(sets):
            total[j] += canvas.objective(model, clean, words, noise, t).item()
    return (total / 4).tolist()


def study_sets():
    """Train on 100 examples and compare 76 from each of three groups."""
    observed = scenes.cache("train", 1, 51)
    fresh = scenes.cache("train", 1, 52)
    dev = scenes.cache("dev", 2, 72)
    n = len(dev[0])
    indices = torch.randperm(100, generator=torch.Generator().manual_seed(666))[:n]
    sets = [(codes[indices], words[indices]) for codes, words, _ in (observed, fresh)]
    sets.append(dev[:2])
    return (observed[0][:100], observed[1][:100]), sets


def measure():
    training, sets = study_sets()
    step = 0
    rows = []

    def record(model, average, opt, loss, share):
        nonlocal step
        canvas.advance(model, average, opt, loss, share)
        step += 1
        if step % 250 == 0:
            train, redrawn, held = compare(average, sets)
            rows.append({"step": step, "seen": train, "redrawn": redrawn, "held": held})
            print(rows[-1], flush=True)

    canvas.fit(steps=2500, train_data=training, step_fn=record)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "memorisation.csv")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Choose a fresh file.")
    torch.set_num_threads(1)
    rows = measure()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(rows, args.out)
