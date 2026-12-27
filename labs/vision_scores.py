"""Optional Inception FID and raw OpenCLIP cosine on the Stage 7 scene draws.

All weights must be local. See stage7/README.md for the two checkpoints.
Only this advanced experiment needs torchvision, open_clip_torch and pytorch-fid.
"""

import argparse
import hashlib
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import metrics, scenes
from .boxoffice import write
from .practice import ROOT

INCEPTION_NAME = "pt_inception-2015-12-05-6726825d.pth"
INCEPTION_HASH = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"
CLIP_HASH = "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6"


def check_file(path, wanted):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != wanted:
            raise ValueError(
                f"Use the checkpoint listed in stage7/README.md for {path}"
            )


class Extractors:
    def __init__(self, weights, device="cpu", batch=16):
        if batch < 1:
            raise ValueError("Use a positive batch size.")
        check_file(
            Path(torch.hub.get_dir()) / "checkpoints" / INCEPTION_NAME, INCEPTION_HASH
        )
        check_file(weights, CLIP_HASH)
        clip = import_module("open_clip")
        fid = import_module("pytorch_fid.inception")
        self.batch = batch
        self.device = device
        self.inception = fid.InceptionV3().to(device).eval()
        self.clip, _, self.transform = clip.create_model_and_transforms(
            "ViT-B-32", pretrained=str(weights), device=device
        )
        self.clip.eval()
        self.tokenizer = clip.get_tokenizer("ViT-B-32")

    @torch.no_grad()
    def text(self, captions):
        x = self.tokenizer(captions)
        return torch.cat(
            [
                self.clip.encode_text(batch.to(self.device)).cpu()
                for batch in x.split(self.batch)
            ]
        )

    @torch.no_grad()
    def features(self, rgb):
        """Round identically to RGB bytes for real and generated images."""
        all_fid = []
        all_clip = []
        for batch in rgb.split(self.batch):
            pixels = (batch.detach().cpu().clamp(0, 1) * 255).round().byte()
            inception = self.inception(pixels.float().to(self.device) / 255)[0]
            all_fid.append(inception.flatten(1).cpu())
            views = [
                self.transform(Image.fromarray(x.numpy()))
                for x in pixels.permute(0, 2, 3, 1)
            ]
            all_clip.append(
                self.clip.encode_image(torch.stack(views).to(self.device)).cpu()
            )
        return torch.cat(all_fid), torch.cat(all_clip)


def evaluate(models, folder, split):
    rows = []
    with np.load(folder / f"{split}.npz", allow_pickle=False) as arrays:
        requests = scenes.captions(split)
        repeated, remain = divmod(len(arrays["real"]), len(requests))
        if remain:
            raise ValueError("Expected complete cycles of requests.")
        requests *= repeated
        flip = [
            q.replace(" left ", " right ")
            if " left " in q
            else q.replace(" right ", " left ")
            for q in requests
        ]
        distinct = torch.tensor(
            [
                scenes.order(a) != scenes.order(b)
                for a, b in zip(requests, flip, strict=True)
            ]
        )
        text = models.text(requests)
        reverse = models.text(flip)
        baseline = None
        for name in ["real", *[key for key in arrays.files if key != "real"]]:
            # Compare to the actual codes decoded by the same fixed compressor.
            rgb = scenes.decode(torch.from_numpy(arrays[name]))
            activation, embedding = models.features(rgb)
            if baseline is None:
                baseline = activation
            distance = metrics.frechet(baseline, activation)
            aligned = metrics.alignment(embedding, text)
            wrong = metrics.alignment(embedding, reverse)
            row = {
                "split": split,
                "name": name,
                "n": len(rgb),
                "fid": distance.item(),
                "cosine": aligned.mean().item(),
                "reversed": wrong.mean().item(),
                "n_distinct": int(distinct.sum()),
                "preferred": int(((aligned > wrong) & distinct).sum()),
            }
            print(row, flush=True)
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "out" / "picture_study")
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    target = args.folder / "vision.csv"
    if target.exists():
        raise FileExistsError(target)
    models = Extractors(args.clip, args.device, args.batch)
    rows = evaluate(models, args.folder, "dev") + evaluate(models, args.folder, "test")
    write(rows, target)


if __name__ == "__main__":
    main()
