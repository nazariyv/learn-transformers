"""Shared checks. A blank exercise should never prevent a later experiment."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def seeded(seed=81):
    """Repeat a small CPU experiment without perturbing subsequent draws."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        yield


def attempt(check, *functions):
    """Allow untouched exercises. An actual mistake still raises at its source."""
    try:
        with seeded():
            message = check(*functions)
    except NotImplementedError as err:
        if not str(err).startswith("Exercise "):
            raise
        print(f"Open · {err}")
        return False
    print(f"Agrees · {message}")
    return True


def same(got, expected, why, rtol=2e-5, atol=2e-6):
    """Report what the comparison tests, including mistakes with the right shape."""
    if isinstance(expected, torch.Tensor):
        if not isinstance(got, torch.Tensor) or got.shape != expected.shape:
            raise AssertionError(f"{why} Expected shape {tuple(expected.shape)}.")
        torch.testing.assert_close(
            got, expected, rtol=rtol, atol=atol, msg=why, check_dtype=False
        )
    else:
        np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol, err_msg=why)


def save_weights(model, path):
    """Portable, numeric CPU arrays only. No serialised Python objects."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    np.savez_compressed(path, **state)


def load_weights(model, path):
    with np.load(path, allow_pickle=False) as weights:
        model.load_state_dict({k: torch.from_numpy(weights[k]) for k in weights.files})
    return model
