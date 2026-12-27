"""A caption-conditioned flow Transformer for the Stage 7 capstone.

Two choices for attention (cross vs joint) and two ways to provide time.
Raw image input is a grid of continuous codes, never a discrete class ID.
"""

import argparse
import copy
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from stage3 import dit_layers as layers

from . import images, scenes
from .boxoffice import write
from .practice import ROOT, load_weights, save_weights, seeded


@dataclass(frozen=True)
class Config:
    width: int = 64
    heads: int = 4
    depth: int = 3
    patch: int = 2
    channels: int = 3
    attention: str = "joint"
    time: str = "adaln"
    text_features: int = 0  # positive for contextual embeddings from a frozen encoder

    def __post_init__(self):
        if self.attention not in ("cross", "joint") or self.time not in (
            "adaln",
            "rope",
        ):
            raise ValueError("Use cross or joint attention and adaln or rope time.")
        if self.time == "rope" and self.attention == "cross":
            raise ValueError("The rotary clock experiment uses joint attention.")
        if self.width % (2 * self.heads) or self.width % 4:
            raise ValueError("Even head widths and four positional banks are required.")


def rotate(x, phase):
    a, b = x[..., ::2], x[..., 1::2]
    c, s = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.out = nn.Linear(width, width)

    def forward(self, query, context, phase=None):
        def split(x):
            return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q = split(self.query(query))
        k = split(self.key(context))
        v = split(self.value(context))
        if phase is not None:
            q, k = rotate(q, phase), rotate(k, phase)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.out(y.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.attn = Attention(d, cfg.heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.cross = Attention(d, cfg.heads) if cfg.attention == "cross" else None
        self.controls = nn.Linear(d, 6 * d) if cfg.time == "adaln" else None
        if self.controls is not None:
            nn.init.zeros_(self.controls.weight)
            nn.init.zeros_(self.controls.bias)

    def forward(self, x, text, c, phase):
        def norm(h):
            return F.layer_norm(h, (h.size(-1),))

        if self.controls is not None:
            b, s, g, u, v, h = self.controls(c)[:, None].chunk(6, -1)
        else:
            b = s = u = v = 0.0
            g = h = 1.0
        a = norm(x) * (1 + s) + b
        x = x + g * self.attn(a, a, phase)
        if self.cross is not None:
            x = x + self.cross(norm(x), norm(text))
        return x + h * self.mlp(norm(x) * (1 + v) + u)


class CaptionFlow(nn.Module):
    """Return one velocity vector for each input code, in the same spatial order."""

    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        patch_width = cfg.patch**2 * cfg.channels
        self.image = nn.Linear(patch_width, d)
        self.text = (
            nn.Linear(cfg.text_features, d)
            if cfg.text_features
            else nn.Embedding(len(scenes.WORDS), d)
        )
        if not cfg.text_features:
            self.word_pos = nn.Parameter(torch.randn(1, scenes.MAX_WORDS, d) * 0.35)
            self.context = Attention(d, cfg.heads)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.depth))
        self.head = nn.Linear(d, patch_width)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        if cfg.time == "adaln":
            self.clock = nn.Sequential(
                nn.Linear(8, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU()
            )
            self.affine = nn.Linear(d, 2 * d)
        self.register_buffer("grid", scenes.position_map(8, d), persistent=False)
        if cfg.text_features:
            self.register_buffer(
                "large_grid", scenes.position_map(16, d), persistent=False
            )

    def words(self, tokens):
        if self.cfg.text_features:
            # Contextual rows already contain positions. Bound their scale before projection.
            return self.text(F.layer_norm(tokens, (self.cfg.text_features,)))
        h = self.text(tokens)
        h = h + self.word_pos
        return h + self.context(h, h)

    def forward(self, x, t, tokens):
        cfg = self.cfg
        side = x.size(-1)
        if x.size(-2) != side or side % cfg.patch:
            raise ValueError("Supply square images with a whole number of patches.")
        grid = side // cfg.patch
        if grid == 8:
            pos = self.grid
        elif grid == 16 and cfg.text_features:
            pos = self.large_grid
        else:
            pos = scenes.position_map(grid, cfg.width).to(x.device)
        h = self.image(layers.patchify(x, cfg.patch))
        h = h + pos.to(h.dtype) * 0.5
        text = self.words(tokens)
        count = h.size(1)
        if cfg.attention == "joint":
            h = torch.cat((h, text), dim=1)
        c = phase = None
        if cfg.time == "adaln":
            c = self.clock(layers.time_features(t))
        else:
            # A common rotation cancels in image-image matches. Text stays at angle zero.
            freq = torch.linspace(
                1.0, 8.0, cfg.width // (2 * cfg.heads), device=x.device
            )
            times = F.pad(t[:, None].expand(-1, count), (0, text.size(1)))
            phase = times[:, None, :, None] * freq
        for block in self.blocks:
            h = block(h, text, c, phase)
        h = F.layer_norm(h[:, :count], (cfg.width,))
        if c is not None:
            b, s = self.affine(c).chunk(2, -1)
            h = layers.modulate(h, b, s)
        return layers.unpatchify(self.head(h), cfg.patch, side, side)


def training_pair(clean, noise, t):
    return layers.bridge(noise, clean, t)


def objective(net, clean, tokens, noise, t, pair=training_pair):
    state, target = pair(clean, noise, t)
    prediction = net(state, t, tokens)
    return (prediction - target).square().mean()


def predict(net, x, t, tokens, strength=1.0, empty=None):
    if strength == 1:
        return net(x, t, tokens)
    if empty is None:
        if net.cfg.text_features:
            raise ValueError("Cache an encoded empty caption before applying guidance.")
        empty = torch.zeros_like(tokens)
    elif len(empty) == 1:
        empty = empty.expand_as(tokens)
    free = net(x, t, empty)
    if strength == 0:
        return free
    return free + strength * (net(x, t, tokens) - free)


@torch.no_grad()
def sample(
    net, start, tokens, steps=24, strength=1.0, empty=None, method="euler", path=False
):
    field = lambda x, t: predict(net, x, t, tokens, strength, empty)
    return images.integrate(field, start, steps, method=method, path=path)


def reference():
    with seeded():
        model = CaptionFlow()
    return (
        load_weights(model, images.RESULTS / "scene.npz").eval().requires_grad_(False)
    )


@torch.no_grad()
def draw(net, captions, *, seed=0, steps=24, strength=1.0, same_start=False):
    device = next(net.parameters()).device
    n = 1 if same_start else len(captions)
    z = torch.randn(n, 3, 16, 16, generator=torch.Generator().manual_seed(seed)).to(
        device
    )
    if same_start:
        z = z.expand(len(captions), -1, -1, -1)
    h = sample(net, z, scenes.ids(captions).to(device), steps, strength)
    return scenes.decode(h).cpu()


def advance(model, average, optimiser, loss, share):
    """One update of the live model, then move the sampler towards its new weights."""
    optimiser.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimiser.step()
    with torch.no_grad():
        for a, w in zip(average.parameters(), model.parameters(), strict=True):
            a.lerp_(w, share)


def fit(
    cfg=Config(),
    *,
    steps=2500,
    batch=32,
    seed=42,
    device="cpu",
    checkpoint=None,
    stop_at=None,
    loss_fn=objective,
    step_fn=advance,
    train_data=None,
    valid_data=None,
    start_weights=None,
):
    if cfg.text_features:
        raise ValueError(
            "For a frozen text encoder use the separate cache-streaming lab."
        )
    if train_data is None:
        train_data = scenes.cache("train", 12, 51)
    if valid_data is None:
        valid_data = scenes.cache("dev", 2, 72)
    train, train_text = train_data[:2]
    xv, tv = valid_data[:2]
    with seeded(seed):
        net = CaptionFlow(cfg)
        if start_weights:
            load_weights(net, start_weights)
        net.to(device)
    avg = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.001, betas=(0.9, 0.95), weight_decay=0.01
    )
    rng = torch.Generator().manual_seed(seed + 10)
    start = 0
    elapsed = 0.0
    history = []
    settings = (vars(cfg), steps, batch, seed, len(train))
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["settings"] != settings:
                raise ValueError("Resume with the same settings.")
            net.load_state_dict(saved["model"])
            avg.load_state_dict(saved["average"])
            opt.load_state_dict(saved["optim"])
            rng.set_state(saved["rng"])
            history = saved["history"]
            start = saved["step"]
            elapsed = saved["seconds"]
    end = min(steps, stop_at) if stop_at is not None else steps
    for i in range(start, end):
        tic = time.perf_counter()
        idx = torch.randint(len(train), (batch,), generator=rng)
        tokens = train_text[idx].clone()
        tokens[torch.rand(batch, generator=rng) < 0.12] = 0
        x = train[idx]
        z = torch.randn(x.shape, generator=rng)
        t = torch.rand(batch, generator=rng)
        loss = loss_fn(net, x.to(device), tokens.to(device), z.to(device), t.to(device))
        lr = (
            0.001
            * min(1.0, (i + 1) / 100)
            * (0.6 + 0.4 * math.cos(math.pi * i / steps))
        )
        opt.param_groups[0]["lr"] = lr
        step_fn(net, avg, opt, loss, max(0.02, 1 / (i + 1)))
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        elapsed += time.perf_counter() - tic
        if (i + 1) % 250 == 0 or i + 1 == end:
            validation = torch.Generator().manual_seed(144)
            with torch.no_grad():
                z = torch.randn(xv.shape, generator=validation)
                t = torch.rand(len(xv), generator=validation)
                val = loss_fn(
                    avg, xv.to(device), tv.to(device), z.to(device), t.to(device)
                )
            row = {
                "step": i + 1,
                "loss": round(loss.item(), 6),
                "val": round(val.item(), 6),
                "seconds": round(elapsed, 3),
            }
            history.append(row)
            print(row, flush=True)
            if checkpoint is not None:
                tmp = checkpoint.with_suffix(".tmp")
                torch.save(
                    {
                        "model": net.state_dict(),
                        "average": avg.state_dict(),
                        "optim": opt.state_dict(),
                        "step": i + 1,
                        "rng": rng.get_state(),
                        "settings": settings,
                        "seconds": elapsed,
                        "history": history,
                    },
                    tmp,
                )
                tmp.replace(checkpoint)
    return avg, history


@torch.no_grad()
def evaluate(
    model, split="dev", *, repeats=2, seed=208, steps=24, strength=1.0, save=None
):
    model = model.cpu().eval()
    captions = scenes.captions(split) * repeats
    target = torch.tensor([scenes.order(c) for c in captions])
    text = scenes.ids(captions)
    bank = scenes.templates()
    z = torch.randn(len(text), 3, 16, 16, generator=torch.Generator().manual_seed(seed))
    start = time.perf_counter()
    generated = sample(model, z, text, steps, strength)
    elapsed = time.perf_counter() - start
    guesses = scenes.classify(generated, bank)
    if save:
        np.savez_compressed(
            save, z=generated.numpy(), pred=guesses.numpy(), target=target.numpy()
        )
    return {
        "steps": steps,
        "strength": strength,
        "seconds": round(elapsed, 4),
        "count": len(text),
        **scenes.metrics(guesses, target),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["joint", "cross", "rope"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "scenes")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cfg = Config(
        attention="cross" if args.mode == "cross" else "joint",
        time="rope" if args.mode == "rope" else "adaln",
    )
    tag = f"{args.mode}_{args.seed}"
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / (tag + ".csv")).exists():
        raise FileExistsError("Use a fresh destination for a new run.")
    model, trace = fit(
        cfg,
        device=args.device,
        steps=args.steps,
        stop_at=args.stop_at,
        seed=args.seed,
        checkpoint=folder / (tag + ".pt"),
    )
    if trace[-1]["step"] == args.steps:
        save_weights(model, folder / (tag + ".npz"))
        write(trace, folder / (tag + ".csv"))
        stats = evaluate(model, save=folder / (tag + "_dev.npz"))
        print(stats, flush=True)
        write([stats], folder / (tag + "_scores.csv"))


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
