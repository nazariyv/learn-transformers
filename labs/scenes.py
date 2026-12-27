"""Original 64-pixel scenes for the text-to-image lab. No files or external assets.

All pictures are defined by a caption and six nuisance variables (two offsets and
one size per object). The model gets only the six words and the noisy image.
"""

import itertools
import math
import random

import torch
import torch.nn.functional as F

COLORS = {
    "red": (0.94, 0.24, 0.20),
    "blue": (0.19, 0.49, 0.99),
    "yellow": (1.0, 0.79, 0.12),
    "green": (0.07, 0.80, 0.49),
}
SHAPES = ("circle", "square", "triangle")
WORDS = ("<empty>", *COLORS, *SHAPES, "left", "right", "of")
OBJECTS = list(itertools.product(COLORS, SHAPES))
MAX_WORDS = 6
BACKGROUND = (0.055, 0.09, 0.15)


def parse(caption):
    words = caption.lower().split()
    if (
        len(words) != 6
        or words[2] not in ("left", "right")
        or words[3] != "of"
        or tuple(words[:2]) not in OBJECTS
        or tuple(words[-2:]) not in OBJECTS
    ):
        raise ValueError(
            "Use two colour–shape pairs, e.g. 'red circle left of blue square'."
        )
    return words


def ids(captions):
    return torch.tensor([[WORDS.index(token) for token in parse(c)] for c in captions])


def order(caption):
    words = parse(caption)
    a = OBJECTS.index(tuple(words[:2]))
    b = OBJECTS.index(tuple(words[-2:]))
    return (a, b) if words[2] == "left" else (b, a)


def caption(left, right, direction="left"):
    a, b = (left, right) if direction == "left" else (right, left)
    return " ".join((*OBJECTS[a], direction, "of", *OBJECTS[b]))


def partitions():
    """Both orders and both wordings of an unordered pair go to the same split."""
    keys = list(itertools.combinations_with_replacement(range(len(OBJECTS)), 2))
    special = tuple(sorted(order("red circle left of blue square")))
    keys.remove(special)
    random.Random(121).shuffle(keys)
    return {"train": keys[20:], "dev": [special, *keys[:9]], "test": keys[9:20]}


def captions(split):
    return [
        caption(a, b, d)
        for i, j in partitions()[split]
        for a, b in ([(i, j)] if i == j else [(i, j), (j, i)])
        for d in ("left", "right")
    ]


def nuisance(count, gen):
    """Latent drawing parameters. Offsets are in pixels of the low-resolution grid."""
    u = torch.rand(count, 2, 3, generator=gen) * 2 - 1
    u[..., 0] *= 0.65
    u[..., 1] *= 1.55
    u[..., 2] = 2.6 + 0.35 * u[..., 2]
    return u


def render(captions, variables, side=64):
    """RGB in [0,1]. One foreground object per half of the image."""
    order_ids = torch.tensor([order(c) for c in captions])
    if variables.shape != (len(captions), 2, 3):
        raise ValueError(
            "Each item needs a horizontal shift, vertical shift and radius."
        )
    colors = torch.tensor(list(COLORS.values()))
    grid = (torch.arange(side) + 0.5) * (16 / side) - 8
    bg = torch.tensor(BACKGROUND)[None, :, None, None]
    image = bg.expand(len(captions), 3, side, side)
    for i, mid in enumerate((-4, 4)):
        shape = (order_ids[:, i] % 3)[:, None, None]
        ink = colors[order_ids[:, i] // 3][:, :, None, None]
        dx, dy, r = variables[:, i, :, None, None].unbind(1)
        x = grid[None, None, :] - mid - dx
        y = grid[None, :, None] - dy
        disk = x.square() + y.square() <= r.square()
        square = (x.abs() <= r) & (y.abs() <= r)
        triangle = (y >= -r) & (y <= r) & (x.abs() <= (y + r) / 2)
        mask = torch.where(shape == 0, disk, torch.where(shape == 1, square, triangle))
        image = torch.where(mask[:, None], ink, image)
    return image


def encode(rgb):
    """A fixed spatial compressor. Keep a visible reconstruction baseline."""
    return (F.avg_pool2d(rgb, 4) - 0.25) / 0.35


def decode(z):
    return F.interpolate(
        (z * 0.35 + 0.25).clamp(0, 1),
        scale_factor=4,
        mode="bilinear",
        align_corners=False,
    )


def cache(split="train", repeats=12, seed=51):
    rows = captions(split) * repeats
    rng = torch.Generator().manual_seed(seed)
    variables = nuisance(len(rows), rng)
    z = [
        encode(render(rows[i : i + 128], variables[i : i + 128]))
        for i in range(0, len(rows), 128)
    ]
    return torch.cat(z), ids(rows), rows


def templates():
    """A nearest-template reader. Vary colour, silhouette, position and size."""
    rows = []
    parameters = []
    labels = []
    for j in range(len(OBJECTS)):
        for dx, dy, r in itertools.product(
            [-0.55, 0.0, 0.55], [-1.4, -0.7, 0.0, 0.7, 1.4], [2.3, 2.6, 2.9]
        ):
            rows.append(caption(j, j))
            parameters.append([[dx, dy, r]] * 2)
            labels.append(j)
    z = encode(render(rows, torch.tensor(parameters)))
    return z[:, :, :, :8].flatten(1), torch.tensor(labels)


@torch.no_grad()
def classify(z, bank):
    """Returns two object IDs per generated code. Always picks a best match."""
    proto, labels = bank
    halves = torch.stack(z.chunk(2, -1), 1).flatten(2)
    index = torch.cdist(halves.flatten(0, 1), proto).argmin(1)
    return labels[index].reshape(len(z), 2)


def metrics(pred, expected):
    right = pred == expected
    colors = pred // 3 == expected // 3
    shapes = pred % 3 == expected % 3
    exact = right.all(1)
    swapped = (pred == expected.flip(1)).all(1) & ~exact
    return {
        "colors": colors.all(1).float().mean().item(),
        "shapes": shapes.all(1).float().mean().item(),
        "both": exact.float().mean().item(),
        "swapped": swapped.float().mean().item(),
    }


def distance_features(z):
    """Low-dimensional image summaries for the metric lesson, not Inception features."""
    rgb = (z * 0.35 + 0.25).clamp(0, 1)
    return F.avg_pool2d(rgb, 4).flatten(1)


def position_map(side, width):
    """Fixed row and column Fourier features, concatenated in row-major order."""
    if width % 4:
        raise ValueError("Width must divide into four equal parts.")
    grid = torch.arange(side)
    angle = grid[:, None] * math.pi / side * torch.arange(1, width // 4 + 1)
    h = torch.cat((angle.sin(), angle.cos()), 1)
    return torch.cat(
        (h[:, None].expand(-1, side, -1), h[None].expand(side, -1, -1)), 2
    ).flatten(0, 1)
