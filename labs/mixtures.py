"""Train on the two earlier corpora in controlled proportions. Stage 4, Lesson 05."""

import argparse
import random
from dataclasses import replace
from pathlib import Path

import torch

from . import runs
from .boxoffice import write
from .decoder import Decoder
from .practice import ROOT, seeded

NAME_FILE = ROOT / "data" / "names.txt"
MIXES = (0, 1, 3, 6, 9, 11, 12)


def earlier_split():
    """Repeat the Stage 1 row split, without changing those experiments."""
    if not NAME_FILE.is_file():
        raise FileNotFoundError("Use Stage 1's load_words() once before retraining.")
    names = NAME_FILE.read_text(encoding="utf-8").splitlines()
    random.Random(42).shuffle(names)
    a, b = int(0.8 * len(names)), int(0.9 * len(names))
    return names[:a], names[a:b], names[b:]


def separate(train, dev, test):
    """One entry per spelling. An existing reservation takes priority over training."""
    reserved = set(test)
    held = set(dev) - reserved
    kept = set(train) - held - reserved
    return sorted(kept), sorted(held), sorted(reserved)


def names():
    train, dev, _ = separate(*earlier_split())
    rng = random.Random(2026)
    docs = []
    for rows in [train, dev]:
        rng.shuffle(rows)
        docs.append(runs.encode("\n".join(rows) + "\n")[0])
    return tuple(docs)


def fit(name_rows, seed, steps=500):
    """Use the same two candidate batches for every mixture at the given seed."""
    if name_rows not in range(runs.BATCH + 1) or steps <= 0:
        raise ValueError("Choose 0–12 name rows and a positive number of updates.")
    (a, av), (b, bv) = names(), runs.corpus()
    with seeded(seed):
        model = Decoder(replace(runs.MODERN, width=32))
    optimiser = runs.Optimisers(model)
    rng = torch.Generator().manual_seed(seed + 1)
    for i in range(steps):
        x1, y1 = runs.batch(a, rng)
        x2, y2 = runs.batch(b, rng)
        x = torch.cat((x1[:name_rows], x2[name_rows:]))
        y = torch.cat((y1[:name_rows], y2[name_rows:]))
        model.zero_grad(set_to_none=True)
        loss = runs.token_loss(model(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimiser.step(runs.factor(i, steps))
    scores = {}
    model.eval()
    with torch.no_grad():
        for domain, doc, draw in [("names", av, 406), ("plays", bv, 405)]:
            x, y = runs.batch(doc, torch.Generator().manual_seed(draw), size=256)
            scores[domain] = runs.token_loss(model(x), y).item()
    return {"name_rows": name_rows, "seed": seed, "updates": steps, **scores}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=runs.SEEDS)
    p.add_argument("--out", type=Path, default=ROOT / "out" / "mixtures.csv")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("Choose a fresh results file.")
    torch.set_num_threads(1)
    trials = []
    for seed in args.seeds:
        for rows in MIXES:
            trials.append(fit(rows, seed))
            print(trials[-1], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(trials, args.out)
