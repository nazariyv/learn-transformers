"""Optional training on a local FLUX.2-klein cache. No network or encoder required.

The default is a short single-device timing run. Validation uses fixed development
examples. Test captions are read only when explicitly requested during sampling.
"""

import argparse
import json
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import canvas, frozen
from .practice import load_weights, save_weights, seeded


@dataclass(frozen=True)
class Plan:
    steps: int = 100
    batch: int = 8
    width: int = 256
    depth: int = 4
    heads: int = 4
    seed: int = 57
    lr: float = 0.0002
    time: str = "adaln"
    schedule: str = "uniform"
    subset: int = 0
    drop: float = 0.12
    interval: int = 1000
    sample_steps: int = 16

    def __post_init__(self):
        if (
            min(
                self.steps,
                self.batch,
                self.width,
                self.depth,
                self.heads,
                self.interval,
                self.sample_steps,
            )
            < 1
        ):
            raise ValueError("Use positive counts.")
        if self.schedule not in ("uniform", "logit-normal") or not 0 <= self.drop < 1:
            raise ValueError("Check time distribution and caption dropout.")
        if self.lr <= 0 or self.subset < 0:
            raise ValueError("Check learning rate and subset.")


def architecture(plan, features):
    return canvas.Config(
        width=plan.width,
        heads=plan.heads,
        depth=plan.depth,
        patch=1,
        channels=128,
        time=plan.time,
        text_features=features,
    )


def parameter_count(plan, features=2560):
    with torch.device("meta"):
        net = canvas.CaptionFlow(architecture(plan, features))
    return sum(p.numel() for p in net.parameters())


def training_batch(cache, ids, plan, rng, *, validation=False):
    idx = ids[torch.randint(len(ids), (plan.batch,), generator=rng)]
    clean, words = cache.batch(idx)
    if not validation:
        mask = torch.rand(len(clean), generator=rng) < plan.drop
        if mask.any():
            words[mask] = cache.empty
    z = torch.randn(clean.shape, generator=rng)
    if plan.schedule == "uniform" or validation:
        t = torch.rand(len(z), generator=rng)
    else:
        t = torch.randn(len(z), generator=rng).sigmoid()
    return clean, words, z, t


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def autocast(device):
    kind = torch.device(device).type
    return torch.autocast(kind, dtype=torch.bfloat16, enabled=kind == "cuda")


def objective(model, examples, device):
    clean, words, z, t = (x.to(device) for x in examples)
    y, target = canvas.training_pair(clean, z, t)
    with autocast(device):
        prediction = model(y, t, words)
    return (prediction.float() - target).square().mean()


@torch.no_grad()
def make_grid(model, shape, words, empty, steps, strength, seed):
    device = next(model.parameters()).device
    start = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    with autocast(device):
        x = canvas.sample(
            model, start.to(device), words.to(device), steps, strength, empty.to(device)
        )
    return x.float().cpu()


def check_start(folder, settings):
    """An interrupted first interval has no weights yet. It can be replayed."""
    entries = list(folder.iterdir())
    if not entries:
        return
    spec = folder / "settings.json"
    if not spec.is_file() or any(
        not p.is_file()
        or p.is_symlink()
        or not re.fullmatch(
            r"settings\.json|trace\.(json|partial)|checkpoint\.partial|grid_\d{8}\.npz",
            p.name,
        )
        for p in entries
    ):
        raise FileExistsError("Use a fresh run directory or its matching checkpoint.")
    if json.loads(spec.read_text()) != settings:
        raise ValueError("The interrupted run used a different cache or plan.")


def check_transfer(warm, settings):
    """A new resolution is fine. Changing what an embedding means is different."""
    spec = Path(warm).with_name("settings.json")
    if not spec.is_file():
        return  # A standalone state dictionary has no run history to compare.
    previous = json.loads(spec.read_text())
    if previous["config"] != settings["config"]:
        raise ValueError("A warm start needs the same model architecture.")
    for key in ("format", "models", "layers", "length", "features"):
        if previous["cache"][key] != settings["cache"][key]:
            raise ValueError(
                f"Warm start would change the frozen representation ({key})."
            )


def train(cache, folder, plan=Plan(), *, device="cpu", warm=None, stop_after=None):
    """Run to plan.steps, saving one resumable checkpoint and fixed prompt grids."""
    end = plan.steps if stop_after is None else min(plan.steps, stop_after)
    if not 1 <= end <= plan.steps:
        raise ValueError("Choose a positive stopping step.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cfg = architecture(plan, cache.config["features"])
    settings = {
        "config": asdict(cfg),
        "plan": asdict(plan),
        "cache": cache.config,
        "side": cache.side,
        "warm": str(Path(warm).resolve()) if warm else None,
    }
    train_ids = cache.ids["train"]
    if plan.subset:
        if plan.subset > len(train_ids):
            raise ValueError("The overfit subset exceeds the available training data.")
        train_ids = train_ids[: plan.subset]
    checkpoint = folder / "checkpoint.pt"
    if not checkpoint.exists():
        check_start(folder, settings)
        if warm:
            check_transfer(warm, settings)
    with seeded(plan.seed):
        net = canvas.CaptionFlow(cfg)
        if warm and not checkpoint.exists():
            load_weights(net, warm)
        avg = canvas.CaptionFlow(cfg).requires_grad_(False).eval()
        avg.load_state_dict(net.state_dict())
    net.to(device)
    avg.to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=plan.lr, betas=(0.9, 0.95), weight_decay=0.01
    )
    rng = torch.Generator().manual_seed(plan.seed + 1)
    begin = 0
    trace = []
    total = 0.0
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["settings"] != settings:
            raise ValueError("Resume with exactly the same data and plan.")
        net.load_state_dict(state["model"])
        avg.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        trace = state["trace"]
        total = trace[-1]["seconds"]
        begin = trace[-1]["step"]
        del state
    frozen.write_json(folder / "settings.json", settings)
    window = 0.0
    read_time = 0.0
    since = begin
    for i in range(begin, end):
        tic = time.perf_counter()
        batch = training_batch(cache, train_ids, plan, rng)
        read_time += time.perf_counter() - tic
        opt.zero_grad(set_to_none=True)
        loss = objective(net, batch, device)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        warmup = min(500, max(1, plan.steps // 10))
        rate = (
            plan.lr
            * min(1.0, (i + 1) / warmup)
            * (0.55 + 0.45 * math.cos(math.pi * i / plan.steps))
        )
        opt.param_groups[0]["lr"] = rate
        opt.step()
        with torch.no_grad():
            for a, b in zip(avg.parameters(), net.parameters(), strict=True):
                a.lerp_(b, max(0.001, 1 / (i + 1)))
        sync(device)
        elapsed = time.perf_counter() - tic
        total += elapsed
        window += elapsed
        if i == 0 or i + 1 in (10, 100, end) or (i + 1) % plan.interval == 0:
            fixed = torch.Generator().manual_seed(73)
            with torch.no_grad():
                losses = [
                    objective(
                        avg,
                        training_batch(
                            cache, cache.ids["dev"], plan, fixed, validation=True
                        ),
                        device,
                    )
                    for _ in range(4)
                ]
                val = torch.stack(losses).mean().item()
            count = (i + 1 - since) * plan.batch
            row = {
                "step": i + 1,
                "loss": loss.item(),
                "dev": val,
                "grad": norm.item(),
                "lr": rate,
                "seconds": total,
                "examples_s": count / window,
                "read_seconds": read_time,
                "window": window,
            }
            print(row, flush=True)
            trace.append(row)
            frozen.write_json(folder / "trace.json", trace)
            window = read_time = 0.0
            since = i + 1
        if (i + 1) % plan.interval == 0 or i + 1 == end:
            ids = (train_ids if plan.subset else cache.ids["dev"])[:16]
            real, text = cache.batch(ids)
            pred = make_grid(
                avg, real.shape, text, cache.empty, plan.sample_steps, 1.0, 174
            )
            np.savez_compressed(
                folder / f"grid_{i + 1:08d}.npz",
                pred=pred.numpy(),
                ids=ids.numpy(),
                real=real.numpy(),
            )
            tmp = folder / "checkpoint.partial"
            torch.save(
                {
                    "settings": settings,
                    "model": net.state_dict(),
                    "ema": avg.state_dict(),
                    "optimizer": opt.state_dict(),
                    "rng": rng.get_state(),
                    "trace": trace,
                },
                tmp,
            )
            tmp.replace(checkpoint)
    if end == plan.steps and not (folder / "average.npz").exists():
        partial = folder / "average.partial.npz"
        save_weights(avg, partial)
        partial.replace(folder / "average.npz")
    return avg, trace


def restore(folder, device):
    folder = Path(folder)
    settings = json.loads((folder / "settings.json").read_text())
    with seeded():
        net = canvas.CaptionFlow(canvas.Config(**settings["config"]))
    model = (
        load_weights(net, folder / "average.npz")
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    return model, settings


@torch.no_grad()
def evaluate_from_cache(
    cache, folder, split, device, *, count=16, steps=24, strength=1.0, seed=174
):
    net, info = restore(folder, device)
    if info["cache"] != cache.config or info["side"] != cache.side:
        raise ValueError("Use the exact cache and resolution of this run.")
    if count < 1 or not math.isfinite(strength):
        raise ValueError("Use positive sample count and finite strength.")
    if strength != 1 and info["plan"]["drop"] == 0:
        raise ValueError("This run never trained the empty caption.")
    ids = cache.ids[split][:count]
    real, text = cache.batch(ids)
    pred = make_grid(net, real.shape, text, cache.empty, steps, strength, seed)
    return pred, [cache.rows[i]["caption"] for i in ids.tolist()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--side", type=int, default=128)
    p.add_argument("--device", default="cpu")
    p.add_argument("--warm", type=Path)
    p.add_argument("--stop-after", type=int)
    for name, default in asdict(Plan()).items():
        p.add_argument(
            "--" + name.replace("_", "-"), type=type(default), default=default
        )
    args = p.parse_args()
    plan = Plan(**{key: getattr(args, key) for key in asdict(Plan())})
    cache = frozen.Cache(args.cache, args.side)
    print("Parameters", parameter_count(plan, cache.config["features"]))
    train(
        cache,
        args.run,
        plan,
        device=args.device,
        warm=args.warm,
        stop_after=args.stop_after,
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
