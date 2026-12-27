"""Working versions of earlier exercises so each Stage 3 lesson can start fresh.

The notebooks introduce the pieces before importing them in the next lesson.
Time always runs from noise (0) to data (1).
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


# 01 and 02. A field takes a batch of states and one scalar time per example.
@torch.no_grad()
def euler(field, start, steps):
    if steps < 1:
        raise ValueError("Use a positive number of steps.")
    x = start
    for i in range(steps):
        t = x.new_full((len(x),), i / steps)
        x = x + field(x, t) / steps
    return x


def bridge(z, x, t):
    """Paired training location and velocity, valid for points, images and codes."""
    time = t.reshape(len(t), *([1] * (x.ndim - 1)))
    return (1 - time) * z + time * x, x - z


def flow_loss(prediction, target):
    return (prediction - target).square().mean()


# 04. Flatten pixels channel first within each patch. Rows of patches come first.
def patchify(x, p):
    b, c, h, w = x.shape
    if p < 1 or h % p or w % p:
        raise ValueError("Patch size must divide both image dimensions.")
    grid = x.reshape(b, c, h // p, p, w // p, p)
    return grid.permute(0, 2, 4, 1, 3, 5).reshape(b, (h // p) * (w // p), c * p * p)


def unpatchify(tokens, p, h, w):
    b, n, d = tokens.shape
    if p < 1 or h % p or w % p or n != (h // p) * (w // p) or d % (p * p):
        raise ValueError("Patch dimensions and grid must describe the same image.")
    grid = tokens.reshape(b, h // p, w // p, d // (p * p), p, p)
    return grid.permute(0, 3, 1, 4, 2, 5).reshape(b, d // (p * p), h, w)


def positions(row, col):
    grid = row[:, None, :] + col[None, :, :]
    return grid.reshape(len(row) * len(col), -1)


class ImageAttention(nn.Module):
    """Stage 2 multi-head attention, with all spatial positions visible."""

    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError("Each head must have the same width.")
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x):
        b, n, d = x.shape
        together = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads)
        q, k, v = together.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.out(y.transpose(1, 2).reshape(b, n, d))


# 05. The clock is low dimensional. A learned MLP uses these smooth features.
def time_features(t):
    angles = math.pi * t[:, None] * t.new_tensor([1.0, 2.0, 4.0, 8.0])
    return torch.cat((angles.sin(), angles.cos()), dim=-1)


def modulate(x, shift, scale):
    return x * (1 + scale[:, None, :]) + shift[:, None, :]


class DiTBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        self.attn = ImageAttention(width, heads)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.controls = nn.Linear(width, 6 * width)
        nn.init.zeros_(self.controls.weight)
        nn.init.zeros_(self.controls.bias)

    def forward(self, x, c):
        b1, s1, g1, b2, s2, g2 = self.controls(c).chunk(6, dim=-1)
        a = self.attn(modulate(self.norm1(x), b1, s1))
        r = x + g1[:, None, :] * a
        m = self.mlp(modulate(self.norm2(r), b2, s2))
        return r + g2[:, None, :] * m


class DiT(nn.Module):
    """Small velocity model for square images or spatial codes."""

    def __init__(self, side=28, channels=1, p=4, width=64, heads=4, depth=3):
        super().__init__()
        if p < 1 or side % p:
            raise ValueError("The patch size must divide the image side.")
        self.side, self.p = side, p
        patch_width = channels * p * p
        self.embed = nn.Linear(patch_width, width)
        self.row = nn.Parameter(0.1 * torch.randn(side // p, width))
        self.col = nn.Parameter(0.1 * torch.randn(side // p, width))
        self.clock = nn.Sequential(
            nn.Linear(8, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.blocks = nn.ModuleList([DiTBlock(width, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.final_controls = nn.Linear(width, 2 * width)
        self.readout = nn.Linear(width, patch_width)
        for layer in (self.final_controls, self.readout):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def predict(self, x, c):
        h = self.embed(patchify(x, self.p)) + positions(self.row, self.col)
        for block in self.blocks:
            h = block(h, c)
        shift, scale = self.final_controls(c).chunk(2, dim=-1)
        out = self.readout(modulate(self.norm(h), shift, scale))
        return unpatchify(out, self.p, self.side, self.side)

    def forward(self, x, t):
        return self.predict(x, self.clock(time_features(t)))


# 06. A separate index represents a missing request. Zero remains a real digit.
NULL = 10


class ConditionalDiT(DiT):
    def __init__(self, width=64, **options):
        super().__init__(width=width, **options)
        self.label = nn.Embedding(11, width)
        nn.init.normal_(self.label.weight, std=0.1)

    def forward(self, x, t, labels=None):
        if labels is None:
            labels = torch.full((len(x),), NULL, device=x.device)
        c = self.clock(time_features(t)) + self.label(labels)
        return self.predict(x, c)


def hide_labels(labels, draws, probability=0.15):
    return torch.where(draws < probability, NULL, labels)


def guided(model, x, t, labels, strength):
    missing = torch.full_like(labels, NULL)
    free = model(x, t, missing)
    asked = model(x, t, labels)
    return free + strength * (asked - free)


# 07. The notebook supplies the probability model for these two networks.
class SpatialVAE(nn.Module):
    def __init__(self):
        super().__init__()
        # Image side 28 -> 14 -> 7 -> 4. Four means and four log variances.
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 24, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 8, 1),
        )
        # Code side 4 -> 7 -> 14 -> 28. Only clip the output for display.
        self.decode = nn.Sequential(
            nn.Conv2d(4, 64, 3, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(64, 48, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(48, 24, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(24, 16, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )

    def encode(self, x):
        return self.encoder(x).chunk(2, dim=1)
