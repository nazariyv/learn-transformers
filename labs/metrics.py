"""Small evaluation primitives. Keep the choice of feature extractor explicit."""

import math

import torch
import torch.nn.functional as F


def covariance(features):
    if features.ndim != 2 or len(features) < 2:
        raise ValueError("Need at least two rows of features.")
    x = features.double()
    if not torch.isfinite(x).all():
        raise ValueError("Features must be finite.")
    centered = x - x.mean(0)
    return centered.T @ centered / (len(x) - 1)


def root_psd(matrix):
    """Positive square root of a symmetric positive semidefinite matrix."""
    a = matrix.double()
    values, vectors = torch.linalg.eigh((a + a.mT) / 2)
    if values.min().item() < -1e-8 * max(1.0, values.abs().max().item()):
        raise ValueError("Expected a covariance or other positive semidefinite matrix.")
    return (vectors * values.clamp_min(0).sqrt()) @ vectors.mT


def frechet(real, generated):
    """Squared 2-Wasserstein distance between moment-matched Gaussians."""
    if real.ndim != 2 or generated.ndim != 2 or real.shape[1] != generated.shape[1]:
        raise ValueError("Use two matrices with the same feature width.")
    x, y = real.double(), generated.double()
    if max(len(x), len(y)) < x.shape[1]:
        if (
            min(len(x), len(y)) < 2
            or not torch.isfinite(x).all()
            or not torch.isfinite(y).all()
        ):
            raise ValueError("Need at least two finite rows in each sample.")
        # The singular values of U V^T are the square roots of the
        # nonzero eigenvalues of (U^T U)^(1/2) (V^T V) (U^T U)^(1/2).
        u = (x - x.mean(0)) / math.sqrt(len(x) - 1)
        v = (y - y.mean(0)) / math.sqrt(len(y) - 1)
        std_cost = (
            u.square().sum()
            + v.square().sum()
            - 2 * torch.linalg.svdvals(u @ v.T).sum()
        )
        return ((x.mean(0) - y.mean(0)).square().sum() + std_cost).clamp_min(0)
    a, b = covariance(x), covariance(y)
    root = root_psd(a)
    overlap = root_psd(root @ b @ root)
    center = (x.mean(0) - y.mean(0)).square().sum()
    return (center + torch.trace(a + b - 2 * overlap)).clamp_min(0)


def alignment(image, text):
    """One raw cosine per pair. Supply features from a shared embedding space."""
    if image.ndim != 2 or image.shape != text.shape:
        raise ValueError("Use one text feature per image in a shared space.")
    for x in (image, text):
        if not torch.isfinite(x).all() or (x.norm(dim=-1) == 0).any():
            raise ValueError("The cosine is undefined for these embeddings.")
    return F.cosine_similarity(image.double(), text.double(), dim=1)


def paired_interval(a, b, *, repeats=10000, seed=40):
    """Percentile bootstrap on independent, matched units. Returns A minus B."""
    x, y = (
        torch.as_tensor(a, dtype=torch.float64),
        torch.as_tensor(b, dtype=torch.float64),
    )
    if x.ndim != 1 or len(x) < 2 or x.shape != y.shape or repeats < 1:
        raise ValueError("Supply two aligned vectors of independent units.")
    delta = (x - y).cpu()
    if not torch.isfinite(delta).all():
        raise ValueError(
            "Remove or account for missing pairs before computing the interval."
        )
    rng = torch.Generator().manual_seed(seed)
    block = max(1, min(repeats, 1000000 // len(x)))
    values = []
    for i in range(0, repeats, block):
        ids = torch.randint(len(x), (min(repeats - i, block), len(x)), generator=rng)
        values.append(delta[ids].mean(1))
    q = torch.quantile(
        torch.cat(values), torch.tensor([0.025, 0.975], dtype=torch.float64)
    )
    return delta.mean().item(), q[0].item(), q[1].item()


def wilson(successes, total, z=1.959963984540054):
    """Two-sided score interval for independent binary trials, default 95%."""
    if not 0 <= successes <= total or total <= 0 or z <= 0:
        raise ValueError("Use a positive trial count and a valid number of successes.")
    p = successes / total
    center = p + z * z / (2 * total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2))
    denom = 1 + z * z / total
    return max(0.0, (center - half) / denom), min(1.0, (center + half) / denom)
