"""Checks and counterexamples for the scaling experiments."""

import numpy as np
import torch

from . import decoder as lm
from .practice import same


def clean(fn):
    docs = ["A room", " Stage   LEFT ", "a ROOM", "Exit", "stage left", "Room", "  "]
    held = [" STAGE left", "A   window"]
    result = fn(docs, held)
    assert list(result) == ["A room", "Exit", "Room"], (
        "Remove empty rows and exact canonical matches. Keep the first wording and original order."
    )
    assert list(fn(["  A\tline", "a line", "exit!"], ["exit"])) == [
        "  A\tline",
        "exit!",
    ], (
        "Use a canonical key for comparison. Keep punctuation and return original documents."
    )
    return "The held-out copy and duplicate disappear without removing a distinct document."


def matrices(fn):
    for w, k, l in [(24, 1, 3), (32, 4, 2), (64, 2, 1)]:
        cfg = lm.Config(width=w, kv_heads=k, layers=l, vocab=37)
        model = lm.Decoder(cfg)
        expected = sum(
            m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Linear)
        )
        assert fn(w, cfg.hidden, cfg.heads, k, l, 37) == expected, (
            "Count both K and V at their reduced width. Count the vocabulary projection only once."
        )
    return "The formula matches every dense matrix used at each token for three decoder designs."


def cost(fn):
    assert fn(10, 10, 50, 2, 1, 1) == (30000, 600000), (
        "For 500 targets, count six operations per projection weight, then both attention products."
    )
    a, b = fn(500, 4, 64, 32, 3, 100)
    x, y = fn(500, 2, 128, 32, 3, 100)
    assert (a, b) == (6 * 500 * 256 * 100, 12 * 3 * 4 * 64**2 * 32 * 100), (
        "Include batch, layers and updates exactly where computation repeats."
    )
    assert x == a and y == 2 * b, (
        "At fixed tokens, longer context changes the attention term."
    )
    return "Same token count, twice the context. Only the attention estimate doubles."


def optimum(fn):
    # Synthetic, unit exponents give a closed form. C=6ND.
    n, d = fn(600.0, 4.0, 1.0, 1.0, 1.0)
    same(
        [n, d],
        [20.0, 5.0],
        "For exponent one, equalise A/N and B/D and satisfy the budget.",
    )
    for c in [10000.0, 1e7]:
        n, d = fn(c, 0.8, 3.1, 0.28, 0.31)
        same(n * d, c / 6, "The product must use the full budget.")
        same(
            0.28 * 0.8 * n ** (-0.28),
            0.31 * 3.1 * d ** (-0.31),
            "Balance marginal gains in log units. Include the exponents.",
        )
    return "Both the budget and the stationary condition hold with unequal exponents."


def winner(fn):
    a = np.array([[1.0, 6.0, 1.0], [2.0, 2.0, 2.0], [4.0, 7.0, 3.0]])
    assert fn(a) == 1, (
        "Choose the smallest mean loss across seeds. A lucky run should not choose the design."
    )
    assert fn(a[:, ::-1]) == 1 and fn(a[::-1]) == 1, (
        "Changing the order of seeds should never change the design."
    )
    assert fn(a[[1, 0, 2]]) == 0, "Return the row index in the supplied order."
    return "Each width gets one vote after averaging its own repeated trials."


def vertex(fn):
    x = np.array([1.0, 3.0, 7.0, 15.0, 23.0])
    y = 0.7 * (np.log(x) - np.log(5)) ** 2 + 1.3
    same(fn(x, y), 5.0, "Interpolate in log size and transform back to size units.")
    noisy = y.copy()
    noisy[[0, 4]] += 20
    same(fn(x, noisy), 5.0, "Use only the measured minimum and its two neighbours.")
    assert fn(x, np.arange(5.0)) is None and fn(x, np.arange(5.0)[::-1]) is None, (
        "Without a point on either side the minimum is unbracketed."
    )
    return "A local log-quadratic can refine an interior winner and declines to invent an edge optimum."


def fit(fn):
    x = np.array([1.0, 2.0, 8.0, 100.0])
    for floor in (0.0, 1.5):
        y = floor + 4.2 * x ** (-0.3)
        same(
            fn(x, y, floor),
            [4.2, 0.3],
            "Subtract the floor before taking logarithms. Report the positive decay exponent.",
        )
    y = np.array([3.0, 2.6, 1.9, 1.65])
    a, b = fn(x, y, 1.0)
    residual = np.log(y - 1) - np.log(a) + b * np.log(x)
    same(
        [residual.sum(), residual @ np.log(x)],
        [0.0, 0.0],
        "The fitted residual must be orthogonal to both columns of the log-linear design.",
    )
    return "The fit recovers the exact curve and satisfies both normal equations on noisy values."


def forecast(fn):
    x = np.array([1.0, 2.0, 3.0, 5.0])
    y = np.array([4.0, 2.0, 4.0 / 3, 100.0])
    same(
        fn(x, y, 0.0),
        0.8,
        "The last cost is known. Its measured loss cannot enter the fit.",
    )
    same(fn(x, y + 2.0, 2.0), 2.8, "Add the assumed loss floor back after predicting.")
    y[-1] = -1.0
    same(
        fn(x, y, 0.0),
        0.8,
        "Remove the last measurement before applying any transformation.",
    )
    return "Changing the hidden answer leaves the prediction unchanged."


def pair(fn):
    a = np.array([0.4, 1.5, 0.2, 1.2])
    b = a + np.array([0.1, 0.6, 0.3, 0.2])
    ix = np.array(
        [[0, 0, 0, 0], [0, 1, 2, 3], [2, 2, 3, 1], [3, 3, 1, 1], [1, 1, 1, 1]]
    )
    expected = np.array([-0.1, -0.3, -0.35, -0.4, -0.6])
    same(
        fn(a, b, ix),
        expected,
        "Each row draws complete seed pairs with replacement. Use A minus B.",
    )
    same(
        fn(a, a + 0.1, ix),
        np.full(len(ix), -0.1),
        "A constant within-seed difference has no resampling spread.",
    )
    return "Resampling preserves pairing even when the two runs have very different seed baselines."


def params(fn):
    same(
        fn(32, 32, 0.01),
        [0.01, 0.01, 0.01, 1.0],
        "At base width all three raw matrices use the base learning rate.",
    )
    same(
        fn(128, 32, 0.02),
        [0.02, 0.005, 0.02, 0.25],
        "Scale the hidden rate and forward readout multiplier. Do not shrink the readout rate a second time.",
    )
    same(
        fn(24, 8, 0.03),
        [0.03, 0.01, 0.03, 1 / 3],
        "Use the width ratio, not the absolute width.",
    )
    return "A fourfold width changes two factors. The base network is unchanged."


def motion(fn):
    x = torch.tensor([[1.0, 2.0], [-3.0, 4.0]])
    y = x + torch.tensor([[1.0, -1.0], [2.0, -2.0]])
    same(
        fn(x, y),
        torch.tensor(2.5).sqrt(),
        "Measure the RMS of the changes. Signed changes can cancel.",
    )
    same(
        fn(x, y),
        fn(x.repeat(2, 4), y.repeat(2, 4)),
        "Duplicating the features cannot change the per-coordinate statistic.",
    )
    return "The measure sees opposing changes and is comparable across widths."


def transfer(fn):
    a = np.array([[3.0, 2.0, 6.0], [5.0, 4.0, 3.0]])
    b = np.array([[2.1, 1.9, 2.0], [1.7, 2.0, 1.1]])
    i, gap = fn(a, b)
    assert i == 1, (
        "Pick an index using only small-model losses, averaging rows over seeds."
    )
    same(
        gap,
        0.4,
        "At large width subtract the best large-width mean from the loss at the chosen index.",
    )
    i, gap = fn(b, a)
    assert i == 2, "Repeat with small and large roles swapped."
    same(gap, 1.5, "Measure the price of transfer in validation loss units.")
    return "The proxy alone selects the rate. The larger sweep only grades that choice."


def separate(fn):
    train = ["emma", "ella", "emma", "eva", "maya", "lia"]
    dev = ["emma", "zoe", "amy", "zoe"]
    test = ["zoe", "eve", "maya", "zoe"]
    a, b, c = fn(train, dev, test)
    assert (a, b, c) == (
        ["ella", "eva", "lia"],
        ["amy", "emma"],
        ["eve", "maya", "zoe"],
    ), "Keep one copy. Reserve test spellings before assigning development ones."
    assert fn(["emma"], [], ["emma"]) == ([], [], ["emma"]), (
        "A word shared between training and test belongs only to test."
    )
    assert len(train) == 6 and len(dev) == 4 and len(test) == 4, (
        "Leave the original split intact."
    )
    return "Every spelling occurs once, and earlier reservations take priority."


def coverage(fn):
    import itertools

    for n, length, k in [(6, 3, 2), (5, 1, 3), (7, 6, 1), (5, 2, 0), (12, 4, 3)]:
        # Enumerate possible starts on purpose. This checks the formula without using it.
        sizes = []
        windows = [set(range(s + 1, s + length + 1)) for s in range(n - length)]
        for selected in itertools.product(windows, repeat=k):
            sizes.append(len(set().union(*selected)))
        same(
            fn(n, length, k),
            np.mean(sizes),
            "Count positions 1 to n−1. Each draw can repeat earlier starts.",
        )
    return "The expectation agrees with enumeration, including the two edges and zero draws."


def mixture(fn):
    data = np.array(
        [[[2.0, 4.0], [1.0, 5.0]], [[2.0, 1.0], [3.0, 2.0]], [[5.0, 7.0], [6.0, 8.0]]]
    )
    for weight, expected in ((0.0, 1), (1.0, 0), (0.75, 0), (0.7, 1)):
        assert fn(data, weight) == expected, (
            "The last axis contains names then plays. Average over seeds within each recipe."
        )
    tied = np.zeros((5, 3, 2))
    assert fn(tied, 0.2) == 0, "Use the first minimiser for ties."
    return "A change of evaluation mixture can change the choice with all model weights frozen."
