"""Reproduce the Stage 3L and 4 training measurements on Tiny Shakespeare.

Run from the repo root. CPU, float32, one thread in the recorded experiments.
No downloads. Read the CSVs without training if the Stage 2 file is absent.
"""

import csv
import hashlib
import math
import time
from dataclasses import replace
from functools import lru_cache

import torch
import torch.nn.functional as F

from .decoder import Config, Decoder
from .practice import ROOT, load_weights, save_weights, seeded

CORPUS = ROOT / "data" / "shakespeare.txt"
TRACES = ROOT / "labs" / "results"
BASE = Config(
    kv_heads=4, rotary=False, qk_norm=False, rms=False, gated=False, bias=True
)
MODERN = Config()
BATCH, LENGTH = 12, 64
WIDTHS = (8, 16, 24, 32, 48, 64, 96, 128)
BUDGETS = (12, 30, 75, 180, 450)  # billions of approximate training FLOPs
SEEDS = (11, 37, 71, 101)
ALPHABET = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


@lru_cache(maxsize=1)
def corpus():
    if not CORPUS.is_file():
        raise FileNotFoundError(
            "Run Stage 2's load_shakespeare() once before training."
        )
    text = CORPUS.read_text(encoding="utf-8")
    if "".join(sorted(set(text))) != ALPHABET:
        raise ValueError("Expected Stage 2's 65-character Tiny Shakespeare alphabet.")
    ids = {ch: i for i, ch in enumerate(ALPHABET)}
    data = torch.tensor([ids[ch] for ch in text])
    cut = int(0.9 * len(data))
    return data[:cut], data[cut:]


def encode(text):
    return torch.tensor([[ALPHABET.index(ch) for ch in text]])


def decode(ids):
    return "".join(ALPHABET[i] for i in ids.flatten().tolist())


def batch(doc, rng, size=BATCH, length=LENGTH):
    start = torch.randint(len(doc) - length, (size, 1), generator=rng)
    chunks = doc[start + torch.arange(length + 1)]
    return chunks[:, :-1], chunks[:, 1:]


def token_loss(logits, targets):
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


def factor(i, steps, kind="cosine"):
    """The update index i runs from 0 through steps-1, inclusive."""
    if not 0 <= i < steps or kind not in ("cosine", "wsd"):
        raise ValueError("Use 0 <= i < steps and 'cosine' or 'wsd'.")
    warm = max(1, round(0.1 * steps))
    if i < warm:
        return (i + 1) / warm
    progress = (i + 1 - warm) / (steps - warm)
    if kind == "wsd":
        return 1 - 0.9 * max(0.0, (progress - 0.75) * 4)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


def polar_step(g, iterations=5):
    """Muon-style quintic iteration in fp32. The result is approximate."""
    if g.ndim != 2:
        raise ValueError("Use a single hidden matrix.")
    x = g.float()
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(iterations):
        a = x @ x.T
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * (a @ a)) @ x
    return x.T if tall else x


class Optimisers:
    """AdamW everywhere or Muon-style updates on hidden matrices only."""

    def __init__(self, model, *, use_muon=False, lr=0.003, matrix_lr=0.02, decay=0.1):
        self.lr, self.matrix_lr, self.decay = lr, matrix_lr, decay
        self.matrices = []
        regular, vectors = [], []
        for name, p in model.named_parameters():
            if use_muon and p.ndim == 2 and name.startswith("blocks."):
                self.matrices.append((p, torch.zeros_like(p)))
            elif p.ndim == 2:
                regular.append(p)
            else:
                vectors.append(p)
        self.adam = torch.optim.AdamW(
            [
                {"params": regular, "weight_decay": decay},
                {"params": vectors, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=(0.9, 0.95),
        )

    @torch.no_grad()
    def step(self, mult=1.0):
        for group in self.adam.param_groups:
            group["lr"] = self.lr * mult
        self.adam.step()
        for p, velocity in self.matrices:
            if p.grad is None:
                continue
            velocity.lerp_(p.grad, 0.05)
            update = polar_step(p.grad.lerp(velocity, 0.95))
            lr = self.matrix_lr * mult
            scale = math.sqrt(max(1, p.size(0) / p.size(1)))
            p.mul_(1 - lr * self.decay).add_(update, alpha=-lr * scale)


def matrix_count(cfg):
    """Per-token matrix weights, including readout. Exclude lookups and vectors."""
    d = cfg.width
    attn = 2 * d**2 * (1 + cfg.kv_heads / cfg.heads)
    feed = (3 if cfg.gated else 2) * d * cfg.hidden
    return int(cfg.layers * (attn + feed) + d * cfg.vocab)


def fit(
    cfg=MODERN,
    steps=500,
    seed=11,
    *,
    lr=0.003,
    matrix_lr=0.02,
    use_muon=False,
    schedule="cosine",
    device="cpu",
    every=None,
    model_factory=Decoder,
):
    """Train a fresh model. Report the same 256 held-out windows for every run."""
    train, val = corpus()
    with seeded(seed):
        model = model_factory(cfg).to(device)
    optim = Optimisers(model, use_muon=use_muon, lr=lr, matrix_lr=matrix_lr)
    rng = torch.Generator().manual_seed(seed + 1)
    xv, yv = batch(val, torch.Generator().manual_seed(405), size=256)
    xv, yv = xv.to(device), yv.to(device)
    trace = []
    elapsed = 0.0
    for i in range(steps):
        start = time.perf_counter()
        x, y = batch(train, rng)
        model.zero_grad(set_to_none=True)
        loss = token_loss(model(x.to(device)), y.to(device))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        optim.step(factor(i, steps, schedule))
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        elapsed += time.perf_counter() - start
        if i + 1 == steps or (every and (i + 1) % every == 0):
            with torch.no_grad():
                model.eval()
                val_loss = token_loss(model(xv), yv)
                model.train()
            n = matrix_count(cfg)
            tokens = (i + 1) * BATCH * LENGTH
            trace.append(
                {
                    "seed": seed,
                    "width": cfg.width,
                    "n": n,
                    "params": sum(p.numel() for p in model.parameters()),
                    "step": i + 1,
                    "tokens": tokens,
                    "flops": 6 * n * tokens,
                    "train": round(loss.item(), 6),
                    "val": round(val_loss.item(), 6),
                    "grad": round(norm.item(), 5),
                    "seconds": round(elapsed, 4),
                }
            )
    return model.eval(), trace


def records(name):
    """Numeric columns stay numeric in the notebooks."""

    def convert(x):
        try:
            return int(x) if x.isdigit() else float(x)
        except ValueError:
            return x

    with (TRACES / f"{name}.csv").open(newline="") as f:
        return [{k: convert(v) for k, v in row.items()} for row in csv.DictReader(f)]


def reference():
    """The Stage 3L model, trained for 500 updates, seed 11."""
    with seeded():
        model = Decoder(MODERN)
    return load_weights(model, TRACES / "theatre.npz").eval()


def ablations():
    cfg = BASE
    yield "stage2-style", cfg
    for label, change in [
        ("no bias", {"bias": False}),
        ("RMS", {"rms": True}),
        ("gated", {"gated": True}),
        ("rotary", {"rotary": True}),
        ("grouped", {"kv_heads": 2}),
        ("QK norm", {"qk_norm": True}),
    ]:
        cfg = replace(cfg, **change)
        yield label, cfg


def grid():
    for width in WIDTHS:
        cfg = replace(MODERN, width=width)
        for budget in BUDGETS:
            cost = 6 * matrix_count(cfg) * BATCH * LENGTH
            yield budget, cfg, round(budget * 1e9 / cost)


def jobs(study, seed):
    if study == "scale":
        for budget, cfg, steps in grid():
            yield {"budget": budget}, {"cfg": cfg, "steps": steps, "seed": seed}
    elif study == "ablation":
        for label, cfg in ablations():
            yield {"change": label}, {"cfg": cfg, "seed": seed, "every": 50}
    elif study == "optim":
        for method in ("adamw", "muon"):
            for curve in ("cosine", "wsd"):
                yield (
                    {"method": method, "schedule": curve},
                    {
                        "seed": seed,
                        "use_muon": method == "muon",
                        "schedule": curve,
                        "every": 50,
                    },
                )
    else:
        raise ValueError("Unknown study")


def reproduce(study, folder, seeds=SEEDS, device="cpu"):
    """Use a new output name so running a lab never replaces supplied evidence."""
    folder.mkdir(parents=True, exist_ok=True)
    print("Corpus SHA256", hashlib.sha256(CORPUS.read_bytes()).hexdigest())
    with (folder / f"{study}.csv").open("x", newline="") as f:
        writer = None
        for seed in seeds:
            for tags, kwargs in jobs(study, seed):
                model, trace = fit(device=device, **kwargs)
                if study == "ablation" and seed == 11 and tags["change"] == "QK norm":
                    save_weights(model, folder / "theatre.npz")
                for row in trace:
                    rec = {**tags, **row}
                    if writer is None:
                        writer = csv.DictWriter(
                            f, fieldnames=list(rec), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(rec)
                f.flush()
                print(
                    tags,
                    seed,
                    row["width"],
                    row["step"],
                    row["val"],
                    row["seconds"],
                    flush=True,
                )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["ablation", "optim", "scale"])
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "study")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    reproduce(args.study, args.out, args.seeds, args.device)
