"""Counterexamples and correctness checks for Stage 6."""

import torch
import torch.nn.functional as F

from .practice import same


def quantise(fn):
    a = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0], [-7.0, 0.5, 1.5, 6.6], [-0.07, 0.0, 0.03, 0.07]]
    )
    codes, s = fn(a, 4)
    same(
        codes,
        torch.tensor([[0, 0, 0, 0], [-7, 0, 2, 7], [-7, 0, 3, 7]]),
        "Each row has its own peak. Use nearest ties-to-even rounding.",
    )
    assert codes.dtype == torch.int8, "Use signed byte containers before packing."
    same(
        s,
        torch.tensor([[1.0], [1.0], [0.01]]),
        "Return one scale per row. Give an all-zero group scale one.",
    )
    q, scale = fn(a, 8)
    assert int(q.min()) == -127 and int(q.max()) == 127
    assert ((q * scale - a).abs() <= scale / 2 + 1e-6).all(), (
        "Unclipped error cannot exceed half a scale."
    )
    return "Zero groups, very different ranges and both bit widths round correctly."


def packing(fn):
    q = torch.tensor([[-8, 7, 0, 0], [-7, 1, 3, -2]], dtype=torch.int8)
    out = fn(q)
    same(
        out,
        torch.tensor([[240, 136], [145, 107]], dtype=torch.uint8),
        "Offset by eight and put the first value in the low four bits.",
    )
    assert out.dtype == torch.uint8
    return "The signed pair (−8, 7) occupies a single byte with value 240."


def unpack(fn):
    data = torch.arange(256, dtype=torch.uint8).view(16, 16)
    q = fn(data)
    ref = torch.tensor(
        [
            [c for byte in row for c in (byte % 16 - 8, byte // 16 - 8)]
            for row in data.tolist()
        ],
        dtype=torch.int8,
    )
    same(
        q,
        ref,
        "Recover low then high for each byte. Convert to a signed type before subtracting eight.",
    )
    assert q.dtype == torch.int8
    return "All 256 possible bytes decode with the expected order and sign."


def pages(fn):
    for lengths, size in [([0, 4, 5], 4), ([3, 1, 8, 9], 8), ([0], 16)]:
        pages = sum(len(range(0, n, size)) for n in lengths)
        assert fn(lengths, size) == (pages, pages * size - sum(lengths)), (
            "Round each request up separately. A zero-length request takes no page."
        )
    return "Different requests cannot borrow each other's half-filled page."


def address(fn):
    table = [7, 2, 9]
    for i, want in [(0, (7, 0)), (3, (7, 3)), (4, (2, 0)), (9, (9, 1))]:
        assert fn(table, 4, i) == want, (
            "Divide the logical position by page size. Look up the quotient, keep the remainder."
        )
    return "A consecutive token can begin a physically distant page."


def service(fn):
    trace = [["A", "B"], ["A"], ["A", "C"], [], ["D"]]
    rows = fn(trace, {"A": 0, "B": 0, "C": 1, "D": 4})
    assert rows == {"A": (1, 3), "B": (1, 1), "C": (2, 2), "D": (1, 1)}, (
        "The first tick ends at time one. Subtract arrival from both completion times."
    )
    return "Queueing delay counts toward both first-token and total latency."


def acceptance(fn):
    p = torch.tensor([0.5, 0.2, 0.3, 0.0])
    q = torch.tensor([0.2, 0.8, 0.0, 0.0])
    y = fn(p, q)
    same(
        y,
        torch.tensor([1.0, 0.25, 0.0, 0.0]),
        "Use p divided by q only where q proposes. Cap the probability at one.",
    )
    same(q * y, torch.minimum(p, q), "Accepted mass equals the overlap.")
    return (
        "Proposal mass times acceptance equals the smaller probability in every column."
    )


def residual(fn):
    p = torch.tensor([0.5, 0.1, 0.3, 0.1])
    q = torch.tensor([0.2, 0.7, 0.1, 0.0])
    r = fn(p, q)
    same(
        r,
        torch.tensor([0.5, 0.0, 1 / 3, 1 / 6]),
        "Only a target deficit should receive replacement mass.",
    )
    same(
        torch.minimum(p, q) + 0.6 * r,
        p,
        "Accepted and corrected mass must restore the target.",
    )
    return "The correction fills the missing probability exactly, including target-only tokens."


def yield_count(fn):
    same(
        fn([0.5, 0.5, 0.5]),
        1.875,
        "Two accepts require the first and second trials to succeed.",
    )
    same(
        fn([1.0, 0.0, 1.0]),
        2.0,
        "A rejection ends the block. Include one corrective or bonus token.",
    )
    same(fn([]), 1.0, "An empty draft gives the ordinary next-token draw.")
    return "A block writes one token plus the accepted prefix, including all-accepted blocks."


def lanes(fn):
    addresses, live = fn(2, 5, 8)
    same(
        addresses,
        torch.arange(10, 18),
        "Multiply the row by the true width, not the padded launch width.",
    )
    same(
        live,
        torch.tensor([1, 1, 1, 1, 1, 0, 0, 0], dtype=torch.bool),
        "Mask every lane outside this row even if it has a valid global address.",
    )
    assert live.dtype == torch.bool
    return "Row 2 starts at flat index 10. The last three lanes must not touch memory."


def reduce(fn):
    a = torch.tensor([3.0, 4.0, 0.0, 99.0])
    gain = torch.tensor([2.0, -1.0, 1.0, 9.0])
    same(
        fn(a, gain, 3, 1e-6),
        torch.cat((F.rms_norm(a[:3], (3,), gain[:3], 1e-6), torch.zeros(1))),
        "Zero invalid lanes before reduction. Divide by three even when launching four lanes.",
    )
    same(
        fn(torch.zeros(8), torch.ones(8), 5, 1e-6),
        torch.zeros(8),
        "An all-zero row needs epsilon before inversion.",
    )
    return "Changing an unused lane cannot affect the mean or output."


def traffic(fn):
    assert fn(100, 512, 2, 0) == (307200, 307200), (
        "Count one read each for X and gain, then one write for Y."
    )
    assert fn(3, 5, 4, 2) == (420, 180), (
        "Each intermediate is written once and read once."
    )
    return "Each eliminated intermediate removes a full write and a full read in this model."


def route(fn):
    x = torch.tensor([[1.0, 4.0, -1.0, 3.0], [0.0, 2.0, 5.0, -1.0]], requires_grad=True)
    idx, w = fn(x)
    same(
        idx,
        torch.tensor([[1, 3], [2, 1]]),
        "Choose two experts per token, in decreasing score order.",
    )
    ref = torch.stack((x[0, [1, 3]].softmax(0), x[1, [2, 1]].softmax(0)))
    same(w, ref, "Renormalise among the chosen experts. Their weights must sum to one.")
    same(
        torch.autograd.grad(w[:, 0].sum(), x)[0],
        torch.autograd.grad(ref[:, 0].sum(), x)[0],
        "Keep the selected scores differentiable.",
    )
    return "Hard membership and differentiable mixing behave separately."


def dispatch(fn):
    ids = torch.tensor([[0, 1], [0, 2], [1, 2]])
    weights = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]])
    x = torch.tensor([[1.0], [2.0], [3.0]])
    ops = [lambda t: t * 2, lambda t: t * 3, lambda t: -t]
    y, n = fn(x, ops, ids, weights, 1)
    same(
        y,
        torch.tensor([[2.4], [-0.6], [0.0]]),
        "Accumulate both assignments to the first token. Discard a full expert's later assignments.",
    )
    assert list(n) == [1, 1, 1], "Count accepted assignments per expert."
    y, n = fn(x, ops, ids, weights, 3)
    same(
        y,
        torch.tensor([[2.4], [2.2], [3.0]]),
        "Each expert updates its own subset, in original token order.",
    )
    return "Partial and completely dropped tokens are handled without overwriting earlier contributions."


def balance(fn):
    probs = torch.tensor([[0.8, 0.15, 0.05], [0.4, 0.5, 0.1]], requires_grad=True)
    ids = torch.tensor([[0, 1], [1, 0]])
    out = fn(probs, ids)
    same(
        out,
        torch.tensor(1.3875),
        "Count four assignments and average full probabilities over two tokens.",
    )
    grad = torch.autograd.grad(out, probs)[0]
    same(
        grad,
        torch.tensor([[0.75, 0.75, 0.0], [0.75, 0.75, 0.0]]),
        "The hard counts are fixed. The mean probabilities need gradients.",
    )
    return "The penalty reads pre-capacity load and sends gradients through full probabilities."


def superposition(fn):
    dictionary = torch.tensor([[1.0, 0.0, -0.6], [0.0, 1.0, 0.8]])
    signals = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    code, reconstruction = fn(signals, dictionary)
    same(
        code,
        torch.tensor([[1.0, 0.0], [-0.6, 1.8]]),
        "Use columns of the dictionary as encoding directions.",
    )
    same(
        reconstruction,
        torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.8, 1.8]]),
        "Apply the transpose map and rectify negative readings.",
    )
    return (
        "Mixing features can inflate two readings at once, even with unit directions."
    )


def sparse(fn):
    x = torch.tensor(
        [[0.5, -2.0, 1.0, 3.0], [-2.0, -1.0, -3.0, 0.5]], requires_grad=True
    )
    z = fn(x, 2)
    same(
        z,
        torch.tensor([[0.0, 0.0, 1.0, 3.0], [0.0, 0.0, 0.0, 0.5]]),
        "Keep up to two positive scores per row at their original feature indices.",
    )
    same(
        torch.autograd.grad(z.sum(), x)[0],
        (z > 0).float(),
        "Retained positive entries must remain differentiable.",
    )
    return "Only retained positive coordinates pass signal and gradients."


def remove(fn):
    x, z = (
        torch.tensor([[1.0, 3.0], [4.0, 2.0]]),
        torch.tensor([[1.0, 0.0, 5.0], [3.0, 0.0, 8.0]]),
    )
    d = torch.tensor([[0.6, 0.8], [1.0, 0.0], [0.0, 1.0]])
    old = x.clone()
    same(
        fn(x, z, d, 0),
        torch.tensor([[0.4, 2.2], [2.2, -0.4]]),
        "Subtract only the chosen contribution from the real input.",
    )
    same(
        fn(x, z, d, 1),
        old,
        "A silent feature changes nothing. Replacing x by its reconstruction would change it.",
    )
    same(x, old, "Keep the original residual for the control.")
    return "The intervention leaves all other contributions and the reconstruction error intact."


def uneven(fn):
    for counts in ((1, 3), (5, 2, 4), (0, 3, 1)):
        n = sum(counts)
        x = torch.linspace(-2.0, 3.0, n)
        y = torch.arange(n, dtype=torch.float)
        w = torch.tensor(0.7, requires_grad=True)
        terms = (w * x - y).square() / 2
        pieces = [fn(part, n, len(counts)) for part in terms.split(counts)]
        got = torch.stack(pieces).mean()
        ref = terms.mean()
        same(got, ref, "Keep each example's weight, even when a worker has no targets.")
        same(
            torch.autograd.grad(got, w, retain_graph=True)[0],
            torch.autograd.grad(ref, w)[0],
            "Let gradients flow from each worker's sum back to the shared weight.",
        )
    return "Worker averaging recovers the same loss and derivative as one global batch."


def scatter(fn):
    for workers, width in [(2, 8), (3, 12), (4, 8)]:
        rows = torch.randn(workers, width)
        for rank in range(workers):
            got = fn(rows, rank)
            part = width // workers
            expected = sum(row[rank * part : (rank + 1) * part] for row in rows)
            same(
                got,
                expected,
                "Sum corresponding coordinates. Keep the contiguous range for this rank.",
            )
    return "Every worker gets its interval of the sum, for two, three and four workers."


def parallel_mlp(fn):
    for workers in [1, 2, 3, 4]:
        x = torch.randn(5, 3, requires_grad=True)
        up = torch.randn(3, 12, requires_grad=True)
        down = torch.randn(12, 4, requires_grad=True)
        bias = torch.randn(4, requires_grad=True)
        ref = torch.relu(x @ up) @ down + bias
        ys = [
            fn(x, u, d)
            for u, d in zip(up.chunk(workers, 1), down.chunk(workers, 0), strict=True)
        ]
        got = sum(ys) + bias
        same(
            got,
            ref,
            "Match each hidden column to the corresponding down-projection row.",
        )
        probe = torch.randn_like(got)
        inputs = (x, up, down, bias)
        for a, b in zip(
            torch.autograd.grad(got, inputs, probe),
            torch.autograd.grad(ref, inputs, probe),
            strict=True,
        ):
            same(
                a,
                b,
                "Each hidden shard contributes to the derivative of the shared input.",
            )
    return "The split feed-forward layer agrees in value and in all four derivatives."
