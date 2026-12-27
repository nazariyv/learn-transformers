"""Independent examples and invariants for Stage 3L. Contains spoilers."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from . import decoder as lm
from .practice import same


def rms(fn):
    x = torch.tensor([[[3.0, 4.0], [0.0, 0.0]], [[-6.0, 8.0], [1.0, 1.0]]])
    gain = torch.tensor([2.0, -1.0])
    y = fn(x, gain, 1e-6)
    ref = F.rms_norm(x, (2,), gain, 1e-6)
    same(
        y,
        ref,
        "Each position gets its own divisor. A constant, nonzero row must survive.",
    )
    shifted = x.clone()
    shifted[0, 1] = 900.0
    same(
        fn(shifted, gain, 1e-6)[0, 0],
        y[0, 0],
        "A new neighbour cannot affect the first row.",
    )
    same(
        fn(x, gain, 0.25),
        F.rms_norm(x, (2,), gain, 0.25),
        "Add epsilon under the root.",
    )
    return (
        "Each row keeps its direction before the learned gain, including constant rows."
    )


def gated(fn):
    x = torch.tensor([[1.0, -1.0], [0.0, 1.0]], requires_grad=True)
    u = torch.tensor([[1.0, 2.0], [3.0, 0.0], [-2.0, 1.0]])
    g = torch.tensor([[1.0, 1.0], [-1.0, 1.0], [1.0, 2.0]])
    out = torch.tensor([[2.0, 1.0, -1.0], [1.0, -1.0, 1.0]])
    y = fn(x, u, g, out)
    h = F.linear(x, g)
    ref = F.linear(F.linear(x, u) * h * h.sigmoid(), out)
    same(
        y,
        ref,
        "Apply the smooth gate to just one branch. A negative signal can reverse sign.",
    )
    same(
        fn(x, u, torch.zeros_like(g), out),
        torch.zeros_like(x),
        "The zero gate should silence the branch.",
    )
    same(
        torch.autograd.grad(y.sum(), x)[0],
        torch.autograd.grad(ref.sum(), x)[0],
        "Both branches depend on the input.",
    )
    return "The gate selects features independently. Both paths carry derivatives."


def block(fn):
    x = torch.tensor([[1.0, 2.0], [2.0, -3.0]])
    scale = lambda t: t * 2
    flip = lambda t: t.flip(-1)
    zero = torch.zeros_like
    same(
        fn(x, scale, zero, flip, zero),
        x,
        "With both updates zero, the original row must be returned unchanged.",
    )
    same(
        fn(x, scale, flip, flip, scale),
        torch.tensor([[13.0, 14.0], [-2.0, -7.0]]),
        "The second branch must read the first update. Try tracing the first row.",
    )
    return (
        "The skip path is untouched and the second update reads the intermediate state."
    )


def spin(fn):
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, -3.0]])
    y = fn(x, torch.tensor([math.pi / 2, -math.pi / 2, 0.0]))
    same(
        y,
        torch.tensor([[0.0, 1.0], [1.0, 0.0], [2.0, -3.0]]),
        "A positive quarter turn moves right to up.",
    )
    q, k = torch.randn(2, 6, 2)
    a, b = torch.rand(2, 6)
    dot = lambda p, r: (p * r).sum(-1)
    same(
        dot(fn(q, a), fn(k, b)),
        dot(q, fn(k, b - a)),
        "Move the query's rotation to the key by transposing it.",
    )
    return "Quarter turns have the right signs and scores depend only on angular differences."


def rotary(fn):
    x = torch.randn(2, 3, 4, 8)
    pos = torch.tensor([0, 1, 8, 17])
    y = fn(x, pos)
    pairs = torch.view_as_complex(x.reshape(*x.shape[:-1], 4, 2))
    a = pos[:, None] * torch.tensor([1.0, 0.1, 0.01, 0.001])
    expected = torch.view_as_real(pairs * torch.polar(torch.ones_like(a), a)).flatten(
        -2
    )
    same(
        y,
        expected,
        "Count frequencies by coordinate pair. Use the supplied absolute positions.",
    )
    same(y.norm(dim=-1), x.norm(dim=-1), "A rotation cannot change length.")
    return "All four frequencies and a nonconsecutive set of positions agree with complex multiplication."


def grouped(fn):
    q, k, v = torch.randn(2, 6, 3, 4), torch.randn(2, 2, 5, 4), torch.randn(2, 2, 5, 4)
    y = fn(q, k, v)
    expected = []
    for i in range(6):
        score = q[:, i] @ k[:, i // 3].transpose(1, 2) / 2
        expected.append(score.softmax(-1) @ v[:, i // 3])
    same(
        y,
        torch.stack(expected, dim=1),
        "Queries 0, 1 and 2 read bank 0. Consecutive heads share a bank.",
    )
    same(
        fn(q, k, torch.ones_like(v)),
        torch.ones_like(q),
        "Each query averages values across keys.",
    )
    return "Every group sees its own values and the weights sum to one across keys."


def masks(fn):
    for p, t in [(2, 3), (5, 1), (0, 4)]:
        permitted = torch.tensor([[j <= p + i for j in range(p + t)] for i in range(t)])
        got = fn(p, t)
        same(
            got,
            permitted,
            "Column numbers start at 0. Row numbers start at the prefix length.",
        )
        assert got.dtype == torch.bool, (
            "Use a Boolean mask. Numeric zeros and ones would be added to scores."
        )
    return "The first fresh token can see the prefix and itself. The last can see the entire chunk."


def append(fn):
    x = torch.randn(1, 2, 5, 4)
    v = torch.randn_like(x)
    positions = torch.arange(5)
    k0, v0 = fn(None, x[:, :, :2], v[:, :, :2])
    past = (k0, v0)
    k1, v1 = fn(past, x[:, :, 2:], v[:, :, 2:])
    ref = lm.rotate(x, positions)
    same(
        k1,
        ref,
        "Count old entries before rotating the new keys. Old keys were rotated once already.",
    )
    same(v1, v, "Values contain content and do not rotate.")
    same(
        k0,
        ref[:, :, :2],
        "Keeping the prompt cache intact lets two different continuations share it.",
    )
    return (
        "Two chunks and one complete pass leave the same rotated keys and raw values."
    )


def cached(fn):
    model = lm.Decoder(lm.Config(vocab=13, width=32)).eval()
    ids = torch.randint(0, 13, (2, 11))
    with torch.no_grad():
        ref = model(ids)
        for sizes in [[5, 1, 2, 3], [1] * 11, [11]]:
            lengths = []
            hook = model.embed.register_forward_hook(
                lambda mod, inp, out, lengths=lengths: lengths.append(inp[0].shape[1])
            )
            try:
                y = fn(model, ids, sizes)
            finally:
                hook.remove()
            same(
                y,
                ref,
                "All vocabulary scores must agree at every position. Pass each returned state forward.",
            )
            assert lengths == sizes, (
                "Pass only the fresh chunk. Recomputing the prefix gives the same numbers at extra cost."
            )
    return "The full logit table agrees for three partitions. Each input token was embedded once."


def summary(fn):
    s = torch.tensor([1000.0, 1000.0, 999.0])
    v = torch.tensor([[2.0, 1.0], [-1.0, 2.0], [0.0, 1.0]])
    m, z, u = fn(s, v)
    same(m, s.max(), "Use a scalar maximum for this one query.")
    same(
        z,
        torch.tensor(2 + math.exp(-1)),
        "Keep the denominator in units of the largest term.",
    )
    same(
        u,
        torch.tensor([1.0, 3 + math.exp(-1)]),
        "Store an unnormalised weighted sum so more keys can join.",
    )
    return "The row remains finite even with scores near a thousand."


def merge(fn):
    def triple(s, v):
        m = s.max()
        w = (s - m).exp()
        return m, w.sum(), w @ v

    s = torch.tensor([-7.0, -9.0, 4.0, 3.0, 1.0, 20.0])
    v = torch.randn(6, 4)
    a, b, c = triple(s[:2], v[:2]), triple(s[2:5], v[2:5]), triple(s[5:], v[5:])
    for pair, r in [
        (fn(a, b), triple(s[:5], v[:5])),
        (fn(b, a), triple(s[:5], v[:5])),
        (fn(fn(a, b), c), triple(s, v)),
        (fn(c, fn(b, a)), triple(s, v)),
    ]:
        for x, y in zip(pair, r, strict=True):
            same(
                x,
                y,
                "Renormalise BOTH sums from each tile to the same maximum before adding.",
            )
    return "Order and grouping leave the result unchanged up to rounding."


def attend(fn):
    q, k, v = [torch.randn(2, 3, 6, 4, requires_grad=True) for _ in range(3)]
    y = fn(q, k, v)
    scores = (q @ k.transpose(-1, -2)) / 2
    legal = torch.ones(6, 6, dtype=torch.bool).tril()
    ref = scores.masked_fill(~legal, -torch.inf).softmax(-1) @ v
    same(y, ref, "Restrict to past and present before the row softmax.")
    same(
        fn(q, k, v * 3)[:, :, 0],
        3 * v[:, :, 0],
        "The first row must return its only visible value.",
    )
    grads = torch.autograd.grad(y.sum(), (q, k, v))
    for a, b in zip(grads, torch.autograd.grad(ref.sum(), (q, k, v)), strict=True):
        same(
            a,
            b,
            "A matching forward pass must also backpropagate through all three inputs.",
        )
    return "Outputs and all three derivatives agree with the explicit triangle."


def adam(fn):
    w = torch.tensor([1.0, -2.0, 3.0])
    g = torch.tensor([-0.2, 0.0, 1e-5])
    p = nn.Parameter(w.clone())
    p.grad = g.clone()
    torch.optim.AdamW([p], lr=0.03, weight_decay=0.2, eps=1e-4).step()
    same(
        fn(w, g, 0.03, 0.2, 1e-4),
        p.detach(),
        "On step one, the debiased moments are g and g². Decay acts even when g is zero.",
    )
    return "The zero-gradient coordinate shrinks and the tiny gradient still feels epsilon."


def polar(fn):
    g = torch.tensor([[3.0, 0.0], [0.0, -1.0], [0.0, 0.0]])
    p = fn(g)
    same(
        p,
        torch.tensor([[1.0, 0.0], [0.0, -1.0], [0.0, 0.0]]),
        "Keep both singular directions. Drop their unequal sizes.",
    )
    x = torch.randn(3, 6)
    y = fn(x)
    same(
        y @ y.T,
        torch.eye(3),
        "For a wide full-rank matrix the rows should be orthonormal.",
    )
    same(y @ x.T, x @ y.T, "The orientation must come from the given matrix.")
    same(fn(x.T), y.T, "Transposing the input should transpose the answer.")
    same(
        (y * x).sum(),
        torch.linalg.svdvals(x).sum(),
        "Choose the aligned factor, including the signs.",
    )
    return "A tall matrix gets orthonormal columns. A wide one gets orthonormal rows."


def schedules(fn):
    from .runs import factor

    for n in (13, 50, 101):
        for mode in ("cosine", "wsd"):
            actual = [fn(i, n, mode) for i in range(n)]
            expected = [factor(i, n, mode) for i in range(n)]
            same(
                actual,
                expected,
                "Check the last warmup step, the first decay step and the endpoint separately.",
            )
    return "Both curves hit the same peak and the same final multiplier."


def accumulate(fn):
    data = [(torch.randn(n, 3), torch.arange(n) % 2) for n in (1, 4, 2)]
    model = nn.Linear(3, 2)
    x, y = (torch.cat(t) for t in zip(*data, strict=True))
    ref = torch.autograd.grad(F.cross_entropy(model(x), y), tuple(model.parameters()))
    order = []

    def mark(module, inp, out):
        order.append(len(inp[0]))

    handle = model.register_forward_hook(mark)
    try:
        fn(model, data)
    finally:
        handle.remove()
    assert order == [1, 4, 2], (
        "Take one small forward pass per chunk so the complete batch need never fit."
    )
    for p, expected in zip(model.parameters(), ref, strict=True):
        same(
            p.grad,
            expected,
            "Each target has equal weight. A tiny last chunk must contribute less.",
        )
    return "Unequal microbatches give the same weight and bias gradients as a single batch."


def endings(fn):
    logits = torch.randn(3, 7, 8)
    tokens = torch.randint(0, 8, (3, 7))
    starts = torch.tensor([1, 3, 4])
    ends = torch.tensor([7, 6, 5])

    def scalar(i):
        return sum(
            logits[i, j - 1].log_softmax(0)[tokens[i, j]]
            for j in range(starts[i], ends[i])
        )

    expected = torch.stack([scalar(i) for i in range(3)])
    same(
        fn(logits, tokens, starts, ends),
        expected,
        "The first ending token is predicted by the final prompt row. Exclude padding.",
    )
    logits[1, 0] += torch.arange(8) * 10
    logits[2, 4:] *= 4
    same(
        fn(logits, tokens, starts, ends),
        expected,
        "Prompt-only predictions and rows after the ending cannot affect scores.",
    )
    return "Every continuation token is counted once, even when prompts and endings have different lengths."


def budget(fn):
    for tokens, b, t, k, expected in [
        (100, 2, 5, 3, (3, 10)),
        (48, 3, 4, 2, (2, 0)),
        (9, 3, 2, 3, (0, 9)),
    ]:
        assert fn(tokens, b, t, k) == expected, (
            "Count complete updates first. Report the unspent tokens separately."
        )
    return "One update represents the entire accumulation window."
