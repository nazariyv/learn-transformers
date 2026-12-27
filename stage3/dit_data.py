"""Data and display helpers for Stage 3. Importing this module never downloads data."""

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests
import torch

# Keras' copy of LeCun and Cortes' MNIST, with the digest from keras.datasets.mnist.
# Source and attribution in the Stage 3 study guide.
MNIST = Path(__file__).resolve().parents[1] / "data" / "mnist.npz"
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DIGEST = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def mnist(split="train", limit=None):
    """Load small images as (B, 1, 28, 28) in [-1, 1], labels as integers."""
    if split not in ("train", "test"):
        raise ValueError("Use 'train' or 'test'.")
    if not MNIST.exists():
        try:
            response = requests.get(URL, timeout=60)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"MNIST isn't cached. Download {URL} to {MNIST} or retry online."
            ) from exc
        if hashlib.sha256(response.content).hexdigest() != DIGEST:
            raise ValueError("Unexpected MNIST download. The file was not cached.")
        MNIST.parent.mkdir(parents=True, exist_ok=True)
        MNIST.write_bytes(response.content)
    if hashlib.sha256(MNIST.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(
            f"Unexpected contents in {MNIST}. Expected the Keras MNIST archive."
        )
    with np.load(MNIST, allow_pickle=False) as ds:
        x = torch.from_numpy(ds[f"x_{split}"][:limit]).float()
        y = torch.from_numpy(ds[f"y_{split}"][:limit]).long()
    return x[:, None] / 127.5 - 1, y


def dots(n, generator=None):
    """Two equally likely components, centres (±2, 0), standard deviation 1/2."""
    signs = 2 * torch.randint(2, (n,), generator=generator) - 1
    x = torch.randn(n, 2, generator=generator) / 2
    x[:, 0] += 2 * signs
    return x


def scatter(ax, x, title="", *, color="#206392", limit=3.75):
    x = x.detach().cpu()
    ax.scatter(*x.T, s=4, alpha=0.32, c=color, edgecolors="none")
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal", title=title)
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([-2, 0, 2])
    ax.grid(alpha=0.15)


def gallery(images, cols=8, *, row_labels=None, title=None):
    """A row-major grid. Use the same display scale for all samples."""
    x = images.detach().float().cpu()
    if len(x) % cols or x.ndim != 4 or x.size(1) != 1:
        raise ValueError("Give complete rows of grayscale images (B, 1, H, W).")
    rows = len(x) // cols
    width = min(9, 1.1 * cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(width, width * rows / cols), squeeze=False
    )
    for i, ax in enumerate(axes.flat):
        ax.imshow(x[i, 0], cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
        ax.set(xticks=[], yticks=[])
        if row_labels is not None and i % cols == 0:
            ax.set_ylabel(
                str(row_labels[i // cols]), rotation=0, ha="right", va="center"
            )
    if title:
        fig.suptitle(title, y=1.04)
    fig.subplots_adjust(wspace=0.05, hspace=0.07)
    plt.show()


def mnist_split():
    """Keep 5,000 of the training images for validation. Leave the test file alone."""
    x, y = mnist()
    return (x[:55_000], y[:55_000]), (x[55_000:], y[55_000:])


def latent_example():
    """Load the two small models trained in Notebook 07, on CPU without a download."""
    if __package__:
        from stage3.dit_layers import ConditionalDiT, SpatialVAE
    else:
        from dit_layers import ConditionalDiT, SpatialVAE

    path = Path(__file__).with_name("latent_digits.npz")
    with torch.random.fork_rng(devices=[]):
        field = ConditionalDiT(side=4, channels=4, p=1)
        vae = SpatialVAE()
    with np.load(path, allow_pickle=False) as arrays:
        for prefix, model in (("field", field), ("vae", vae)):
            state = {
                key: torch.from_numpy(arrays[f"{prefix}.{key}"])
                for key in model.state_dict()
            }
            model.load_state_dict(state)
            model.eval().requires_grad_(False)
        centre = torch.from_numpy(arrays["centre"])
        scale = torch.from_numpy(arrays["scale"])
    return field, vae, centre, scale
