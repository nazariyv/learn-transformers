"""Measured compression and generation trade-offs continuing Stage 3."""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from stage3 import dit_layers as layers
from stage3 import dit_train as training

from . import images
from .boxoffice import write
from .practice import ROOT, load_weights, save_weights, seeded


@dataclass(frozen=True)
class Setting:
    name: str
    channels: int = 4
    side: int = 4
    beta: float = 0.05
    sampled: bool = False


SETTINGS = [
    Setting("baseline"),
    Setting("narrow", channels=2),
    Setting("fine", side=7),
    Setting("penalty", beta=0.5),
    Setting("draw", sampled=True),
]


def autoencoder(cfg):
    """The 7x7 variant replaces one strided pair by a stride-one pair."""
    net = layers.SpatialVAE()
    if cfg.channels != 4:
        net.encoder[-1] = nn.Conv2d(64, 2 * cfg.channels, 1)
        net.decode[0] = nn.Conv2d(cfg.channels, 64, 3, padding=1)
    if cfg.side == 7:
        net.encoder[4] = nn.Conv2d(48, 64, 3, stride=1, padding=1)
        net.decode[2] = nn.ConvTranspose2d(64, 48, 3, stride=1, padding=1)
    return net


def loss(net, x, beta):
    mean, lv = net.encode(x)
    sample = mean + (lv * 0.5).exp() * torch.randn_like(mean)
    error = (net.decode(sample) - x).square().flatten(1).sum(-1)
    kl = 0.5 * (mean.square() + lv.exp() - lv - 1).flatten(1).sum(-1)
    return (0.5 * error + beta * kl).mean()


def reader():
    with seeded():
        net = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)
        )
    return load_weights(net, images.RESULTS / "reader.npz").requires_grad_(False).eval()


@torch.no_grad()
def read(net, x, y):
    logits = net((x.clamp(-1, 1) + 1) / 2)
    return (logits.argmax(-1) == y).float().mean().item()


def train_reader(folder):
    train, val = images.dataset("mnist")
    net = training.fit_reader(train, val)
    save_weights(net, Path(folder) / "reader.npz")
    print("Reader", read(net, *val))


@torch.no_grad()
def codes(model, data, sampled, seed):
    x, y = data
    rng = torch.Generator().manual_seed(seed)
    chunks = []
    for batch in x.split(256):
        mean, lv = model.encode(batch)
        z = mean
        if sampled:
            z = mean + (lv * 0.5).exp() * torch.randn(mean.shape, generator=rng)
        chunks.append(z)
    return torch.cat(chunks), y


def run(cfg, *, vae_steps=900, field_steps=1200, reader_net=None, save=None):
    train, val = images.dataset("mnist")
    train = (train[0][:16000], train[1][:16000])
    val = (val[0][:1024], val[1][:1024])
    if reader_net is None:
        reader_net = reader()
    start = time.perf_counter()
    with seeded(27):
        net = autoencoder(cfg)
        training.fit_vae(
            net, lambda m, x: loss(m, x, cfg.beta), train, val, vae_steps, batch=32
        )
    seconds = time.perf_counter() - start
    with torch.no_grad():
        x = val[0][:128]
        mean, lv = net.encode(x)
        rng = torch.Generator().manual_seed(63)
        rec = net.decode(mean)
        uncertain = mean + (0.5 * lv).exp() * torch.randn(mean.shape, generator=rng)
        sampled = net.decode(uncertain)
        err = (rec - x).square().mean().item()
        error_sample = (sampled - x).square().mean().item()
        kl = 0.5 * (mean.square() + lv.exp() - 1 - lv).flatten(1).sum(1).mean().item()
    start = time.perf_counter()
    u, y = codes(net, train, cfg.sampled, 51)
    v, w = codes(net, val, cfg.sampled, 52)
    mean = u.mean((0, 2, 3), keepdim=True)
    scale = u.std((0, 2, 3), correction=0, keepdim=True).clamp_min(1e-6)
    cache_time = time.perf_counter() - start
    with seeded(31):
        field = layers.ConditionalDiT(
            side=cfg.side, channels=cfg.channels, p=1, width=48, depth=2
        )
        start = time.perf_counter()
        log = training.fit_field(
            field,
            training.conditional_objective,
            ((u - mean) / scale, y),
            ((v - mean) / scale, w),
            field_steps,
            batch=32,
        )
        training_time = time.perf_counter() - start
    with torch.no_grad():
        labels = torch.arange(10).repeat(20)
        z = torch.randn(len(labels), cfg.channels, cfg.side, cfg.side, generator=rng)
        result = layers.euler(
            lambda h, t: layers.guided(field, h, t, labels, 1.75), z, 24
        )
        generated = net.decode(result * scale + mean)
        score = read(reader_net, generated, labels)
    row = {
        "name": cfg.name,
        "side": cfg.side,
        "channels": cfg.channels,
        "beta": cfg.beta,
        "draw": int(cfg.sampled),
        "vae_seconds": round(seconds, 2),
        "cache_seconds": round(cache_time, 2),
        "field_seconds": round(training_time, 2),
        "reconstruction": err,
        "stochastic": error_sample,
        "kl": kl,
        "val_velocity": log[-1][1],
        "requested": score,
    }
    if save:
        save = Path(save)
        save.mkdir(parents=True, exist_ok=True)
        import numpy as np

        np.savez_compressed(
            save / f"{cfg.name}.npz",
            x=x[:10].numpy(),
            rec=rec[:10].numpy(),
            sampled=sampled[:10].numpy(),
            generated=generated[:10].numpy(),
        )
        write([row], save / f"{cfg.name}.csv")
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "compression")
    parser.add_argument("--field-steps", type=int, default=1200)
    parser.add_argument(
        "--setting",
        choices=[s.name for s in SETTINGS] + ["reader", "all"],
        default="all",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.setting == "reader":
        if (args.out / "reader.npz").exists():
            raise FileExistsError("Choose another output directory for this reader.")
        train_reader(args.out)
    for cfg in SETTINGS:
        if args.setting in (cfg.name, "all"):
            if any((args.out / f"{cfg.name}.{s}").exists() for s in ("npz", "csv")):
                raise FileExistsError("Choose a fresh destination for a repeat.")
            print(run(cfg, save=args.out, field_steps=args.field_steps))
