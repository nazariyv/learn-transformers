"""Inspect reconstructions, decode training grids or sample new captions locally."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import frozen, train_scene


def save_panel(images, labels, out, cols):
    if cols < 1 or len(images) != len(labels) or not len(images):
        raise ValueError("Supply a positive grid width and one caption per image.")
    if not torch.isfinite(images).all():
        raise ValueError("A generated image is non-finite.")
    output = Path(out)
    output.parent.mkdir(exist_ok=True, parents=True)
    info = output.with_suffix(".json")
    if output.exists() or info.exists():
        raise FileExistsError("Choose a new output name.")
    side = images.shape[-1]
    grid = Image.new("RGB", (side * cols, side * math.ceil(len(images) / cols)))
    pixels = (images * 255).round().clamp(0, 255).byte().cpu().permute(0, 2, 3, 1)
    for i, x in enumerate(pixels):
        grid.paste(Image.fromarray(x.numpy()), (i % cols * side, i // cols * side))
    grid.save(output, format="PNG")
    info.write_text(
        json.dumps(labels, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def fresh(folder, models, prompts, *, steps=24, strength=1.0, seed=174, device="cpu"):
    meta = json.loads((Path(folder) / "settings.json").read_text())
    if strength != 1 and meta["plan"]["drop"] == 0:
        raise ValueError("This model has never trained on empty captions.")
    settings = meta["cache"]
    tok, encoder = frozen.load_text(models, device)
    text = frozen.contextual(
        tok, encoder, [*prompts, ""], settings["length"], settings["layers"]
    ).cpu()
    del tok, encoder
    net, _ = train_scene.restore(folder, device)
    sites = meta["side"] // 16
    return train_scene.make_grid(
        net,
        (len(prompts), 128, sites, sites),
        text[:-1],
        text[-1:],
        steps,
        strength,
        seed,
    )


def inspect(cache, ids):
    """Return gallery of originals and decoded codes in the order of the cache."""
    files = frozen.manifest(cache.config["input"])
    originals = frozen.pixels([files[i][0] for i in ids], cache.side)
    codes, _ = cache.batch(ids)
    return originals, codes, [files[i][1] for i in ids]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--cache", type=Path)
    p.add_argument("--side", type=int, default=128)
    p.add_argument("--run", type=Path)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=174)
    p.add_argument("--batch", type=int, default=4)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--rows", nargs="+", type=int)
    g.add_argument("--grid", type=Path)
    g.add_argument("--prompt", nargs="+")
    args = p.parse_args()
    original = None
    if args.prompt:
        if not args.run:
            p.error("Supply --run with a prompt.")
        labels = args.prompt
        codes = fresh(
            args.run,
            args.models,
            labels,
            steps=args.steps,
            strength=args.strength,
            seed=args.seed,
            device=args.device,
        )
    else:
        if not args.cache:
            p.error("Supply --cache when reading training grids or row numbers.")
        cache = frozen.Cache(args.cache, args.side)
        if args.rows:
            original, codes, labels = inspect(cache, args.rows)
        else:
            settings = json.loads((args.grid.parent / "settings.json").read_text())
            if settings["cache"] != cache.config or settings["side"] != args.side:
                raise ValueError(
                    "Grid was produced with a different cache or resolution."
                )
            with np.load(args.grid, allow_pickle=False) as arr:
                codes = torch.from_numpy(np.concatenate((arr["real"], arr["pred"])))
                labels = [cache.rows[i]["caption"] for i in arr["ids"]] * 2
    vae = frozen.load_vae(args.models, args.device)
    rgb = torch.cat([frozen.decode(vae, x).cpu() for x in codes.split(args.batch)])
    if original is not None:
        rgb = torch.cat([original, rgb])
        labels = labels * 2
    n = len(labels) // 2 if not args.prompt else len(labels)
    cols = next(k for k in range(min(8, n), 0, -1) if n % k == 0)
    save_panel(rgb, labels, args.output, cols)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
