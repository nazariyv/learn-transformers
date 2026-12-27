"""An 80-token video DiT and a token accountant for the Stage 7 video lab.

Tensor order is batch, channel, frame, height, width. Frame indices start at zero.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from stage3 import dit_train as training

from . import images
from .boxoffice import write
from .practice import ROOT, load_weights, save_weights, seeded

DIRECTIONS = ("right", "left", "down", "up")
AXES = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))


def token_grid(frames, height, width, stride=(4, 8, 8), patch=(1, 2, 2)):
    """Keep an anchor frame. Reject partial groups instead of quietly discarding them."""
    st, sy, sx = stride
    pt, py, px = patch
    if min(frames, height, width, *stride, *patch) < 1:
        raise ValueError("Lengths and strides must be positive.")
    if (frames - 1) % st or height % sy or width % sx:
        raise ValueError(
            "Use one anchor frame plus whole groups. Pad or crop the input explicitly."
        )
    f, h, w = 1 + (frames - 1) // st, height // sy, width // sx
    if f % pt or h % py or w % px:
        raise ValueError("Each patch must cover a whole number of latent cells.")
    return f // pt, h // py, w // px


def tubes(clip, patch):
    b, c, f, h, w = clip.shape
    pt, py, px = patch
    ft, hy, wx = token_grid(f, h, w, (1, 1, 1), patch)
    split = clip.reshape(b, c, ft, pt, hy, py, wx, px)
    return split.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(
        b, ft * hy * wx, c * pt * py * px
    )


def untube(tokens, grid, patch):
    b, n, d = tokens.shape
    ft, hy, wx = grid
    pt, py, px = patch
    if n != ft * hy * wx or d % (pt * py * px):
        raise ValueError("Token count or width disagrees with the grid.")
    c = d // (pt * py * px)
    split = tokens.reshape(b, ft, hy, wx, c, pt, py, px)
    return split.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(
        b, c, ft * pt, hy * py, wx * px
    )


def pool(clip, stride=2):
    """Anchor, then average each complete group at its ending timestamp."""
    if stride < 1 or (clip.shape[2] - 1) % stride:
        raise ValueError("Need a first frame followed by complete groups.")
    anchor = clip[:, :, :1]
    rest = clip[:, :, 1:].unflatten(2, (-1, stride)).mean(3)
    return torch.cat((anchor, rest), 2)


def encode(clip):
    """Teaching compressor with 2x temporal and spatial reduction."""
    return (F.avg_pool3d(pool(clip), (1, 2, 2)) - 0.08) / 0.24


def decode(code):
    """Causal sample-and-hold display with a spatial bilinear enlargement."""
    x = (code * 0.24 + 0.08).clamp(0, 1)
    h = torch.cat((x[:, :, :-1].repeat_interleave(2, dim=2), x[:, :, -1:]), dim=2)
    return F.interpolate(
        h, scale_factor=(1, 2, 2), mode="trilinear", align_corners=False
    )


def clips(labels, rng):
    """A disc travels at constant speed in a random parallel lane."""
    n = len(labels)
    offsets = (torch.rand(n, 2, generator=rng) - 0.5) * torch.tensor([0.9, 6.0])
    radius = 1.6 + torch.rand(n, 1, 1, 1, generator=rng) * 0.7
    axis = torch.tensor(AXES)[labels]
    across = axis.flip(-1)
    center = 7.5 + axis * offsets[:, :1] + across * offsets[:, 1:]
    pos = center[:, None, :] + axis[:, None, :] * torch.arange(-4, 5)[None, :, None]
    grid = torch.arange(16)
    dx = grid[None, None, None, :] - pos[:, :, 0, None, None]
    dy = grid[None, None, :, None] - pos[:, :, 1, None, None]
    return (radius + 0.5 - torch.sqrt(dx.square() + dy.square())).clamp(0, 1)[:, None]


def dataset(count, seed):
    rng = torch.Generator().manual_seed(seed)
    labels = torch.randint(4, (count,), generator=rng)
    return encode(clips(labels, rng)), labels


def centers(clip):
    """Brightness-weighted (column, row) at every frame. Zero if no mass."""
    ink = clip.mean(1).clamp_min(0)
    rows, cols = torch.meshgrid(
        torch.arange(ink.size(-2), device=ink.device),
        torch.arange(ink.size(-1), device=ink.device),
        indexing="ij",
    )
    weights = ink / ink.sum((-2, -1), keepdim=True).clamp_min(1e-8)
    return torch.stack(
        ((weights * cols).sum((-2, -1)), (weights * rows).sum((-2, -1))), -1
    )


class Motion(images.layers.ConditionalDiT):
    """Same Stage 3 architecture with one additional position vector per frame."""

    def __init__(self):
        super().__init__(side=8, p=2, channels=1, width=48, depth=3)
        self.frame = nn.Parameter(0.1 * torch.randn(5, 48))

    def predict(self, x, c):
        patches = tubes(x, (1, 2, 2))
        spatial = images.layers.positions(self.row, self.col)
        pos = (self.frame[:, None] + spatial[None]).flatten(0, 1)
        h = self.embed(patches) + pos
        for block in self.blocks:
            h = block(h, c)
        shift, scale = self.final_controls(c).chunk(2, dim=-1)
        values = self.readout(images.layers.modulate(self.norm(h), shift, scale))
        return untube(values, (5, 4, 4), (1, 2, 2))


def train(steps=3000, device="cpu"):
    with seeded(932):
        net = Motion().to(device)
    log = training.fit_field(
        net,
        training.conditional_objective,
        dataset(4096, 111),
        dataset(512, 222),
        steps,
        batch=32,
    )
    return net.eval(), log


def reference(steps=3000):
    if steps not in (3000, 10000):
        raise ValueError("Choose the 3,000- or 10,000-update run.")
    with seeded():
        model = Motion()
    file = "motion.npz" if steps == 3000 else "motion_long.npz"
    return load_weights(model, images.RESULTS / file).eval().requires_grad_(False)


def draw(net, labels, *, seed=555, steps=20, strength=1.0, shared=False):
    device = next(net.parameters()).device
    n = 1 if shared else len(labels)
    z = torch.randn(n, 1, 5, 8, 8, generator=torch.Generator().manual_seed(seed)).to(
        device
    )
    codes = images.flow_sample(
        net,
        z.expand(len(labels), -1, -1, -1, -1),
        labels.to(device),
        strength=strength,
        steps=steps,
    )
    return decode(codes).cpu()


def scores(out, labels):
    c = centers(out)
    delta = c[:, -1] - c[:, 0]
    direction = torch.tensor(AXES)
    predicted = (delta @ direction.T).argmax(-1)
    displacement = (delta * direction[labels]).sum(-1)
    return {
        "direction": (predicted == labels).float().mean().item(),
        "travel": displacement.mean().item(),
        "frame_to_frame_change": (c.diff(dim=1).norm(dim=-1)).mean().item(),
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "motion")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "motion.npz").exists():
        raise FileExistsError("Choose a fresh output location.")
    model, trace = train(args.steps, args.device)
    save_weights(model, args.out / "motion.npz")
    write([{"step": n, "loss": v} for n, v in trace], args.out / "motion.csv")
    y = torch.arange(4).repeat(50)
    generated = draw(model, y)
    print(scores(generated, y))
