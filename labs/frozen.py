"""Local-only FLUX.2-klein image and text cache for Stage 7.

The base course needs none of the optional encoder packages or large weights.
The command line takes a local CSV (file, caption, split, optional group) and
an existing model directory. See stage7/README.md before making a large cache.
"""

import argparse
import csv
import hashlib
import json
import shutil
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps


def sizes(items, sequence, features, sides=(128, 256), channels=128):
    """Payload only, one text cache shared by every requested image size."""
    if (
        not sides
        or any(n <= 0 or n % 16 for n in sides)
        or min(items, sequence, features, channels) < 1
    ):
        raise ValueError("Use positive sizes and image sides divisible by sixteen.")
    image_bytes = 2 * items * channels * sum((n // 16) ** 2 for n in sides)
    text_bytes = 2 * items * sequence * features
    return image_bytes, text_bytes


def pack(z):
    """Bring each spatial 2 x 2 block into channels in row-major order."""
    return F.pixel_unshuffle(z, 2)


def unpack(patches):
    return F.pixel_shuffle(patches, 2)


def load_vae(folder, device="cpu"):
    diffusers = import_module("diffusers")
    model = diffusers.AutoencoderKLFlux2.from_pretrained(
        Path(folder) / "vae",
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=torch.float32,
    )
    return model.eval().requires_grad_(False).to(device)


def scale(vae):
    center = vae.bn.running_mean[None, :, None, None]
    std = (vae.bn.running_var[None, :, None, None] + vae.config.batch_norm_eps).sqrt()
    return center, std


@torch.no_grad()
def encode(vae, rgb):
    """RGB is a batch of images in [0,1]. Use the posterior mode."""
    center, std = scale(vae)
    x = rgb.to(center) * 2 - 1
    z = pack(vae.encode(x).latent_dist.mode())
    return (z - center) / std


@torch.no_grad()
def decode(vae, codes):
    center, std = scale(vae)
    z = unpack(codes.to(center) * std + center)
    return (vae.decode(z).sample / 2 + 0.5).clamp(0, 1)


def load_text(folder, device="cpu"):
    tr = import_module("transformers")
    tok = tr.AutoTokenizer.from_pretrained(
        Path(folder) / "tokenizer", local_files_only=True, trust_remote_code=False
    )
    model = tr.AutoModel.from_pretrained(
        Path(folder) / "text_encoder",
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        dtype=torch.bfloat16 if str(device).startswith("cuda") else torch.float32,
    )
    return tok, model.eval().requires_grad_(False).to(device)


@torch.no_grad()
def contextual(tok, model, captions, length=128, layers=(27,)):
    """Keep dense contextual rows, including positions produced by the padded template."""
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": c}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for c in captions
    ]
    items = tok(
        texts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=length,
    )
    device = next(model.parameters()).device
    result = model(
        input_ids=items["input_ids"].to(device),
        attention_mask=items["attention_mask"].to(device),
        use_cache=False,
        output_hidden_states=True,
    )
    return torch.cat([result.hidden_states[i] for i in layers], dim=-1)


def manifest(source):
    """Detect leakage of a filename, caption or declared family between splits."""
    source = Path(source).resolve()
    owners = {}
    items = []
    with source.open(newline="", encoding="utf-8") as handle:
        for line, row in enumerate(csv.DictReader(handle), start=2):
            split = row["split"].strip()
            words = row["caption"].strip()
            file = (source.parent / row["file"]).resolve()
            if split not in ("train", "dev", "test") or not words or not file.is_file():
                raise ValueError(f"Check file, caption and split on line {line}.")
            group = (row.get("group") or "").strip()
            keys = [
                ("file", str(file)),
                ("caption", " ".join(words.casefold().split())),
            ]
            if group:
                keys.append(("group", group))
            for key in keys:
                if owners.setdefault(key, split) != split:
                    raise ValueError(
                        f"A {key[0]} on line {line} occurs in another split."
                    )
            items.append((file, words, split))
    if {item[2] for item in items} != {"train", "dev", "test"}:
        raise ValueError("Use train, dev and test partitions.")
    return items


def pixels(files, side):
    rows = []
    for file in files:
        with Image.open(file) as original:
            rgb = ImageOps.exif_transpose(original).convert("RGB")
            resized = ImageOps.fit(rgb, (side, side), method=Image.Resampling.BICUBIC)
            rows.append(torch.from_numpy(np.array(resized)).permute(2, 0, 1))
    return torch.stack(rows).float() / 255


def as_bits(tensor):
    """Preserve bfloat16 bits in an ordinary, memory-mappable NumPy file."""
    if not torch.isfinite(tensor).all():
        raise ValueError("Non-finite features. Inspect the inputs before continuing.")
    return (
        tensor.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
    )


def from_bits(array):
    if array.dtype != np.uint16:
        raise ValueError("Expected stored bfloat16 bit patterns.")
    return torch.from_numpy(np.asarray(array)).view(torch.bfloat16).float()


def write_json(path, values):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def cache(
    source,
    models,
    out,
    *,
    sides=(128, 256),
    length=128,
    layers=(27,),
    batch=4,
    device="cpu",
    stop_after=None,
):
    source, models, out = map(Path, (source, models, out))
    if len(set(sides)) != len(sides) or batch < 1 or not layers:
        raise ValueError(
            "Use distinct resolutions, positive batch size and at least one layer."
        )
    rows = manifest(source)
    config = json.loads((models / "text_encoder" / "config.json").read_text())
    if min(layers) < 0 or max(layers) > config["num_hidden_layers"]:
        raise ValueError("A text layer index is outside the encoder.")
    width = config["hidden_size"] * len(layers)
    n = len(rows)
    counts = sizes(n, length, width, sides)
    meta = {
        "format": 1,
        "rows": n,
        "sides": list(sides),
        "layers": list(layers),
        "length": length,
        "features": width,
        "manifest": hashlib.sha256(source.read_bytes()).hexdigest(),
        "input": str(source.resolve()),
        "models": str(models.resolve()),
    }
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "progress.json"
    if (out / "complete.json").exists():
        raise FileExistsError("A complete cache already exists.")
    if marker.exists():
        state = json.loads(marker.read_text())
        if state["settings"] != meta:
            raise ValueError(
                "Inputs changed. Create a new cache to keep the encoders aligned."
            )
        start = state["rows"]
    else:
        if any(out.iterdir()):
            raise FileExistsError("Use an empty cache directory.")
        if shutil.disk_usage(out).free < sum(counts) + 2 * length * width:
            raise OSError("Insufficient free space even before metadata.")
        start = 0
        write_json(marker, {"settings": meta, "rows": start})

    def array(name, shape):
        file = out / f"{name}.npy"
        if start and not file.is_file():
            raise FileNotFoundError(file)
        return np.lib.format.open_memmap(
            file, "r+" if start else "w+", dtype=np.uint16, shape=shape
        )

    text = array("text", (n, length, width))
    codes = {
        side: array(f"image{side}", (n, 128, side // 16, side // 16)) for side in sides
    }
    vae = load_vae(models, device)
    tok, encoder = load_text(models, device)
    if start == 0:
        np.save(
            out / "empty.npy", as_bits(contextual(tok, encoder, [""], length, layers))
        )
        with (out / "captions.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["caption", "split"])
            writer.writerows((caption, split) for _, caption, split in rows)
    end = n if stop_after is None else min(n, stop_after)
    for i in range(start, end, batch):
        j = min(end, i + batch)
        data = rows[i:j]
        words = [r[1] for r in data]
        text[i:j] = as_bits(contextual(tok, encoder, words, length, layers))
        for side in sides:
            rgb = pixels([r[0] for r in data], side)
            codes[side][i:j] = as_bits(encode(vae, rgb))
        if j == end or (i - start) // batch % 32 == 31:
            for arr in [text, *codes.values()]:
                arr.flush()
            write_json(marker, {"settings": meta, "rows": j})
            print(f"Encoded {j}/{n}", flush=True)
    if end == n:
        write_json(out / "complete.json", meta)


class Cache:
    """Index rows before decoding the bits. Only requested batches enter RAM."""

    def __init__(self, folder, side):
        folder = Path(folder)
        self.folder = folder
        self.side = side
        self.config = json.loads((folder / "complete.json").read_text())
        if side not in self.config["sides"] or self.config["format"] != 1:
            raise ValueError("Missing resolution or incompatible format.")
        with (folder / "captions.csv").open(newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.codes = np.load(
            folder / f"image{side}.npy", mmap_mode="r", allow_pickle=False
        )
        self.text = np.load(folder / "text.npy", mmap_mode="r", allow_pickle=False)
        self.empty = from_bits(np.load(folder / "empty.npy", allow_pickle=False))
        n = self.config["rows"]
        if (
            self.codes.shape != (n, 128, side // 16, side // 16)
            or self.text.shape != (n, self.config["length"], self.config["features"])
            or self.empty.shape != (1, *self.text.shape[1:])
            or len(self.rows) != n
        ):
            raise ValueError("Cache and metadata disagree.")
        self.ids = {
            s: torch.tensor(
                [i for i, r in enumerate(self.rows) if r["split"] == s],
                dtype=torch.long,
            )
            for s in ("train", "dev", "test")
        }

    def batch(self, ids):
        keys = torch.as_tensor(ids, dtype=torch.long, device="cpu").numpy()
        if keys.ndim != 1 or np.any(keys < 0) or np.any(keys >= len(self.rows)):
            raise IndexError("Use a vector of valid cache row numbers.")
        return from_bits(self.codes[keys]), from_bits(self.text[keys])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sides", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--layers", nargs="+", type=int, default=[27])
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cache(
        args.manifest,
        args.models,
        args.output,
        sides=args.sides,
        layers=args.layers,
        length=args.length,
        batch=args.batch,
        device=args.device,
        stop_after=args.stop_after,
    )
