"""Shared dataset helpers for Stage 1 (Karpathy's makemore names dataset)."""
from pathlib import Path

import requests
import torch

ROOT = Path(__file__).resolve().parent.parent
NAMES_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
NAMES_PATH = ROOT / "data" / "names.txt"


def load_words() -> list[str]:
    if not NAMES_PATH.exists():
        NAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
        NAMES_PATH.write_text(requests.get(NAMES_URL, timeout=30).text)
    return NAMES_PATH.read_text().splitlines()


def vocab(words: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    """'.' (index 0) marks both start and end of a name."""
    chars = sorted(set("".join(words)))
    stoi = {c: i + 1 for i, c in enumerate(chars)}
    stoi["."] = 0
    itos = {i: c for c, i in stoi.items()}
    return stoi, itos


def build_dataset(words: list[str], stoi: dict[str, int], block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sliding-window contexts of length block_size -> next char. Returns (X, Y) long tensors."""
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + ".":
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]
    return torch.tensor(X), torch.tensor(Y)


def splits(words: list[str], seed: int = 42) -> tuple[list[str], list[str], list[str]]:
    """Fixed 80/10/10 train/val/test split. Keep this fixed across ALL experiments."""
    import random

    words = words[:]
    random.Random(seed).shuffle(words)
    n1, n2 = int(0.8 * len(words)), int(0.9 * len(words))
    return words[:n1], words[n1:n2], words[n2:]
