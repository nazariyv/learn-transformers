"""Shared dataset and batching helpers for Stage 2 (GPT from scratch)."""
import shutil
from collections.abc import Callable, Iterable
from pathlib import Path

import requests
import torch

ROOT = Path(__file__).resolve().parent.parent
SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
SHAKESPEARE_PATH = ROOT / "data" / "shakespeare.txt"
NANOGPT_SHAKESPEARE = ROOT / "external" / "nanoGPT" / "data" / "shakespeare_char" / "input.txt"


def load_shakespeare() -> str:
    """Return the ~1.1M-character Tiny Shakespeare corpus (downloads once if missing)."""
    if not SHAKESPEARE_PATH.exists():
        SHAKESPEARE_PATH.parent.mkdir(parents=True, exist_ok=True)
        if NANOGPT_SHAKESPEARE.exists():
            shutil.copyfile(NANOGPT_SHAKESPEARE, SHAKESPEARE_PATH)
        else:
            SHAKESPEARE_PATH.write_text(requests.get(SHAKESPEARE_URL, timeout=30).text)
    return SHAKESPEARE_PATH.read_text(encoding="utf-8")


def char_vocab(
    text: str,
) -> tuple[dict[str, int], dict[int, str], Callable[[str], list[int]], Callable[[Iterable[int]], str]]:
    """Build character-level (stoi, itos, encode, decode) for text."""
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda ids: "".join(itos[int(i)] for i in ids)
    return stoi, itos, encode, decode


def splits(ids: list[int] | torch.Tensor, train_frac: float = 0.9) -> tuple[torch.Tensor, torch.Tensor]:
    """Contiguous train/val split (keeps text order intact, no leakage across split)."""
    t = ids if isinstance(ids, torch.Tensor) else torch.tensor(ids, dtype=torch.long)
    n = int(train_frac * len(t))
    return t[:n], t[n:]


def get_batch(
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: str = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (X, Y) sequences of shape (batch_size, block_size).

    For every position t in 0..block_size-1, Y[b, t] is the very next token after X[b, t].
    """
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    X = torch.stack([data[i : i + block_size] for i in ix])
    Y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return X.to(device), Y.to(device)


def get_device() -> str:
    """Pick the fastest available accelerator: CUDA (e.g. RTX 5090) -> MPS -> CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
