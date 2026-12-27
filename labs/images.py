"""Stage 7. One U-Net, two objectives, and samplers on the noise-to-data clock."""

import argparse
import copy
import hashlib
import math
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from stage3 import dit_data as data
from stage3 import dit_layers as layers

from .practice import ROOT, load_weights, save_weights, seeded

RESULTS = ROOT / "labs" / "results"
CIFAR = ROOT / "data" / "cifar-10-binary.tar.gz"
CIFAR_SHA = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
GRID = 65


def cifar_split(path=CIFAR):
    """Read the official binary training files directly. Never extract archives."""
    path = Path(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != CIFAR_SHA:
            raise ValueError(
                "Expected the University of Toronto CIFAR-10 binary archive."
            )
    tables = []
    with tarfile.open(path, mode="r:gz") as archive:
        for i in range(1, 6):
            member = archive.extractfile(f"cifar-10-batches-bin/data_batch_{i}.bin")
            if member is None:
                raise ValueError("Missing batch.")
            with member:
                tables.append(
                    np.frombuffer(member.read(), dtype=np.uint8).reshape(10000, 3073)
                )
    table = torch.from_numpy(np.concatenate(tables))
    x = table[:, 1:].reshape(-1, 3, 32, 32).float() / 127.5 - 1
    y = table[:, 0].long()
    return (x[:45000], y[:45000]), (x[45000:], y[45000:])


def dataset(name, path=CIFAR):
    if name == "mnist":
        return data.mnist_split()
    if name == "cifar":
        return cifar_split(path)
    raise ValueError("Choose mnist or cifar.")


class Residual(nn.Module):
    """A convolution mixes neighbours. The time and class vector controls each channel."""

    def __init__(self, incoming, outgoing):
        super().__init__()
        self.conv = nn.Conv2d(incoming, outgoing, 3, padding=1)
        self.norm = nn.GroupNorm(4, outgoing, affine=False)
        self.affine = nn.Linear(64, 2 * outgoing)
        self.mix = nn.Conv2d(outgoing, outgoing, 3, padding=1)
        self.skip = (
            nn.Identity() if incoming == outgoing else nn.Conv2d(incoming, outgoing, 1)
        )

    def forward(self, x, c):
        h = self.norm(self.conv(x))
        shift, scale = self.affine(c).chunk(2, -1)
        h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return self.skip(x) + self.mix(F.silu(h))


class TinyUNet(nn.Module):
    """Two levels of spatial downsampling and matching skip connections."""

    def __init__(self, channels=1, width=16):
        super().__init__()
        self.channels = channels
        self.clock = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 64))
        self.label = nn.Embedding(11, 64)
        self.input = nn.Conv2d(channels, width, 3, padding=1)
        self.early = Residual(width, width)
        self.down = Residual(width, 2 * width)
        self.mid = Residual(2 * width, 3 * width)
        self.up = Residual(5 * width, 2 * width)
        self.late = Residual(3 * width, width)
        self.head = nn.Sequential(
            nn.GroupNorm(4, width), nn.SiLU(), nn.Conv2d(width, channels, 3, padding=1)
        )

    def forward(self, x, t, labels=None):
        if labels is None:
            labels = torch.full((len(x),), 10, device=x.device)
        c = self.clock(layers.time_features(t)) + self.label(labels)
        a = self.early(self.input(x), c)
        b = self.down(F.avg_pool2d(a, 2), c)
        h = self.mid(F.avg_pool2d(b, 2), c)
        h = self.up(torch.cat((F.interpolate(h, scale_factor=2), b), 1), c)
        h = self.late(torch.cat((F.interpolate(h, scale_factor=2), a), 1), c)
        return self.head(h)


def coefficients(t):
    """Sine schedule. t=0 is white noise. t=1 is the original image."""
    angle = t * math.pi / 2
    a = angle.sin()
    b = torch.where(t == 1, 0.0, angle.cos())
    return a, b


def expand(t, x):
    return t.reshape(len(t), *([1] * (x.ndim - 1)))


def example(x, z, t, kind):
    if kind == "flow":
        return layers.bridge(z, x, t)
    if kind != "noise":
        raise ValueError("Choose noise or flow.")
    a, b = coefficients(expand(t, x))
    return a * x + b * z, z


def guided(model, x, t, labels, strength):
    if labels is None or strength == 1:
        return model(x, t, labels)
    if strength == 0:
        return model(x, t, None)
    free = model(x, t, None)
    return free + strength * (model(x, t, labels) - free)


def noise_step(x, pred, a, b, next_a, next_b, eta, z, *, clip=True, recompute=True):
    """One DDIM family jump, with eta=1 recovering DDPM posterior variance on adjacent levels."""
    clean = (x - b * pred) / a
    if clip:
        clean = clean.clamp(-1, 1)
        if recompute:
            pred = (x - a * clean) / b
    variance = eta**2 * (next_b / b) ** 2 * (1 - (a / next_a) ** 2)
    sigma = variance.clamp_min(0).sqrt()
    direction = (next_b.square() - variance).clamp_min(0).sqrt()
    return next_a * clean + direction * pred + sigma * z


@torch.no_grad()
def noise_sample(
    model,
    start,
    labels=None,
    *,
    steps=32,
    strength=1.0,
    eta=0.0,
    seed=103,
    step_fn=noise_step,
):
    """Start one grid point above the singular pure-noise endpoint."""
    if not 1 <= steps < GRID or not 0 <= eta <= 1:
        raise ValueError("Use 1–64 jumps with 0 <= eta <= 1.")
    x = start
    rng = torch.Generator(device=start.device).manual_seed(seed)
    grid = torch.linspace(1, GRID, steps + 1, device=x.device).round() / GRID
    a, b = coefficients(grid)
    for i in range(steps):
        pred = guided(model, x, grid[i].expand(len(x)), labels, strength)
        z = (
            torch.randn(x.shape, generator=rng, device=x.device, dtype=x.dtype)
            if eta
            else torch.zeros_like(x)
        )
        x = step_fn(x, pred, a[i], b[i], a[i + 1], b[i + 1], eta, z)
    return x


@torch.no_grad()
def integrate(field, start, steps, *, method="euler", path=False):
    """Batch of t values, common time grid. Heun evaluates both ends of every step."""
    if steps < 1 or method not in ("euler", "heun"):
        raise ValueError("Choose a positive step count and euler or heun.")
    x = start
    saved = [x]
    for i in range(steps):
        t = x.new_full((len(x),), i / steps)
        v = field(x, t)
        proposal = x + v / steps
        if method == "heun":
            second = field(proposal, x.new_full((len(x),), (i + 1) / steps))
            x = x + (v + second) / (2 * steps)
        else:
            x = proposal
        if path:
            saved.append(x)
    return torch.stack(saved) if path else x


@torch.no_grad()
def flow_sample(
    model, start, labels=None, *, steps=32, strength=1.0, method="euler", path=False
):
    return integrate(
        lambda x, t: guided(model, x, t, labels, strength),
        start,
        steps,
        method=method,
        path=path,
    )


def reference(kind="noise"):
    if kind not in ("noise", "flow", "reflow", "consistency", "colour"):
        raise ValueError("Choose a recorded image experiment.")
    with seeded():
        model = TinyUNet(3 if kind == "colour" else 1)
    name = "colour_noise.npz" if kind == "colour" else f"digit_{kind}.npz"
    return load_weights(model, RESULTS / name).eval().requires_grad_(False)


def fit(
    kind,
    train,
    valid,
    *,
    steps=3000,
    batch=32,
    seed=43,
    device="cpu",
    checkpoint=None,
    stop_at=None,
    objective=example,
):
    """Reproducible CPU draws and an exponential moving average of the model."""
    if kind not in ("noise", "flow") or steps < 1:
        raise ValueError("Choose noise or flow, and a positive number of updates.")
    with seeded(seed):
        model = TinyUNet(train[0].shape[1]).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    rng = torch.Generator().manual_seed(seed + 1)
    signature = (kind, tuple(train[0].shape), steps, batch, seed)
    elapsed = 0.0
    start = 0
    trace = []
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        if checkpoint.exists():
            record = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if tuple(record["signature"]) != signature:
                raise ValueError("Resume with the original configuration.")
            start = record["step"]
            elapsed = record["elapsed"]
            trace = record["trace"]
            model.load_state_dict(record["model"])
            ema.load_state_dict(record["ema"])
            opt.load_state_dict(record["optim"])
            rng.set_state(record["rng"])

    def task(net, dataset, gen):
        ids = torch.randint(len(dataset[0]), (batch,), generator=gen)
        x, labels = dataset[0][ids], dataset[1][ids]
        z = torch.randn(x.shape, generator=gen)
        if kind == "noise":
            t = torch.randint(1, GRID, (batch,), generator=gen).float() / GRID
        else:
            t = torch.rand(batch, generator=gen)
        labels = layers.hide_labels(labels, torch.rand(batch, generator=gen))
        h, target = objective(x, z, t, kind)
        pred = net(h.to(device), t.to(device), labels.to(device))
        return (pred - target.to(device)).square().mean()

    end = steps if stop_at is None else min(steps, stop_at)
    for i in range(start, end):
        tic = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        lr = (
            0.001
            * min(1.0, (i + 1) / 100)
            * (0.6 + 0.4 * math.cos(math.pi * i / steps))
        )
        opt.param_groups[0]["lr"] = lr
        loss = task(model, train, rng)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for dest, src in zip(ema.parameters(), model.parameters(), strict=True):
                dest.lerp_(src, max(0.01, 1 / (i + 1)))
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        elapsed += time.perf_counter() - tic
        if (i + 1) % 250 == 0 or i + 1 == end:
            with torch.no_grad():
                fixed = torch.Generator().manual_seed(seed + 2)
                val = (
                    torch.stack([task(ema, valid, fixed) for _ in range(4)])
                    .mean()
                    .item()
                )
            row = {
                "step": i + 1,
                "train": loss.item(),
                "val": val,
                "seconds": round(elapsed, 3),
            }
            trace.append(row)
            print(kind, row, flush=True)
            if checkpoint is not None:
                checkpoint.parent.mkdir(exist_ok=True, parents=True)
                tmp = checkpoint.with_suffix(".tmp")
                torch.save(
                    {
                        "model": model.state_dict(),
                        "ema": ema.state_dict(),
                        "optim": opt.state_dict(),
                        "signature": signature,
                        "step": i + 1,
                        "rng": rng.get_state(),
                        "trace": trace,
                        "elapsed": elapsed,
                    },
                    tmp,
                )
                tmp.replace(checkpoint)
    return ema, trace


def gallery(images, cols=8, labels=None):
    import matplotlib.pyplot as plt

    x = images.detach().clamp(-1, 1).cpu().permute(0, 2, 3, 1)
    rows = math.ceil(len(x) / cols)
    fig, axs = plt.subplots(
        rows,
        cols,
        figsize=(min(11, cols * 1.35), 1.45 * rows),
        squeeze=False,
        layout="constrained",
    )
    for i, ax in enumerate(axs.flat):
        ax.set_xticks([])
        ax.set_yticks([])
        if i < len(x):
            ax.imshow((x[i] + 1) / 2, cmap="gray", vmin=0, vmax=1)
            if i % cols == 0 and labels:
                ax.set_ylabel(labels[i // cols], rotation=0, ha="right", va="center")
        else:
            ax.set_visible(False)
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def main():
    from .boxoffice import write

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["noise", "flow"])
    parser.add_argument("--dataset", choices=["mnist", "cifar"], default="mnist")
    parser.add_argument("--cifar", type=Path, default=CIFAR)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "images")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    name = ("digit" if args.dataset == "mnist" else "colour") + "_" + args.kind
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / (name + ".csv")).exists():
        raise FileExistsError("Choose an empty destination for this run.")
    train, val = dataset(args.dataset, args.cifar)
    model, rows = fit(
        args.kind,
        train,
        val,
        steps=args.steps,
        device=args.device,
        checkpoint=args.out / (name + ".pt"),
        stop_at=args.stop_at,
    )
    if rows[-1]["step"] == args.steps:
        save_weights(model, args.out / (name + ".npz"))
        write(rows, args.out / (name + ".csv"))


if __name__ == "__main__":
    main()
