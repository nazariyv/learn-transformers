"""Checks for Stage 5. The supplied examples include intentionally misleading replies."""

import math

import torch
import torch.nn.functional as F

from .practice import same


def groups(fn):
    assert fn(3, 7) == fn(7, 3), (
        "A reversed arithmetic problem must stay with its original."
    )
    assert fn(2, 8) != fn(3, 7), (
        "Different inputs that happen to add to ten are separate problems."
    )
    assert len({fn(a, b) for a in range(1, 17) for b in range(1, 17)}) == 136, (
        "There are 120 unequal pairs plus 16 equal pairs."
    )
    return (
        "A reversed order cannot cross the split and distinct questions stay distinct."
    )


def parse(fn):
    for s, v, k in [
        ("9 tickets <end>", 9, "direct"),
        ("total 9 <end>", 9, "total"),
        (" 12   tickets <end> ", 12, "direct"),
        ("0 tickets <end>", 0, "direct"),
        ("total 32 <end>", 32, "total"),
    ]:
        assert fn(s) == (v, k), (
            "Check the two reply grammars, including zero and ordinary whitespace."
        )
    for s in [
        "09 tickets <end>",
        "9 or 10 tickets <end>",
        "total -1 <end>",
        "9 tickets",
        "9 tickets <end> extra",
        "total 33 <end>",
        "nine tickets <end>",
        "",
    ]:
        assert fn(s) == (None, None), f"Reject malformed rows, including {s!r}."
    return "The parser reads the entire reply and cannot extract a lucky number from extra text."


def score(fn):
    rows = [
        (2, 3, "5 tickets <end>"),
        (2, 3, "total 5 <end>"),
        (2, 3, "7 tickets <end>"),
        (2, 3, "5"),
    ]
    same(
        fn(rows),
        [0.75, 0.5, 0.25],
        "Each rate divides by all four requests, including the invalid reply.",
    )
    same(
        fn([(4, 3, "total 7 <end>")]),
        [1.0, 1.0, 0.0],
        "The second grammar can be numerically correct without satisfying the direct request.",
    )
    return (
        "Validity, numerical correctness and exact fulfilment have separate numerators."
    )


def align(fn):
    tokens = torch.tensor([[2, 7, 4, 5, 8], [9, 6, 1, 0, 0]])
    starts = torch.tensor([2, 1])
    ends = torch.tensor([5, 3])
    y, mask = fn(tokens, starts, ends)
    same(y, tokens[:, 1:], "Pair every target with the logits one row earlier.")
    same(
        mask,
        torch.tensor([[False, True, True, True], [True, True, False, False]]),
        "Include the first reply token and the stop marker. Skip any right padding.",
    )
    assert mask.dtype == torch.bool
    return (
        "The row after the last prompt input contributes and right padding is excluded."
    )


def likelihood(fn):
    x = torch.randn(3, 7, 9, requires_grad=True)
    tokens = torch.randint(0, 9, (3, 7))
    starts = torch.tensor([1, 4, 2])
    ends = torch.tensor([4, 5, 7])
    y = fn(x, tokens, starts, ends)
    ref = torch.stack(
        [
            sum(
                x[i, j - 1].log_softmax(-1)[tokens[i, j]]
                for j in range(starts[i], ends[i])
            )
            for i in range(3)
        ]
    )
    same(
        y,
        ref,
        "Use one sum per example. Predict a token from the row immediately before it.",
    )
    same(
        torch.autograd.grad(y.sum(), x)[0],
        torch.autograd.grad(ref.sum(), x)[0],
        "Padding and prompt-only rows should have zero direct loss gradient.",
    )
    return "The sum and its derivative match a loop over just the reply tokens."


def sft(fn):
    logits = torch.randn(2, 6, 4, requires_grad=True)
    tokens = torch.randint(0, 4, (2, 6))
    start = torch.tensor([1, 3])
    end = torch.tensor([6, 4])
    loss = fn(logits, tokens, start, end)
    yy = tokens[:, 1:].clone()
    yy[1] = torch.tensor([-100, -100, yy[1, 2].item(), -100, -100])
    ref = F.cross_entropy(logits[:, :-1].flatten(0, 1), yy.flatten())
    same(
        loss,
        ref,
        "Average the six selected targets once. Longer replies contribute more tokens.",
    )
    same(
        torch.autograd.grad(loss, logits)[0],
        torch.autograd.grad(ref, logits)[0],
        "Check the sign and the multiplier on the gradient.",
    )
    return "Prompt, padding and unused final logits have zero direct derivative. Reply targets have equal weight."


def adapter(fn):
    x, w, a, b = (
        torch.randn(5, 3),
        torch.randn(4, 3),
        torch.randn(2, 3),
        torch.randn(4, 2),
    )
    same(
        fn(x, w, a, b, 6),
        x @ (w + 3 * b @ a).T,
        "Scale the low-rank path alone by alpha divided by rank.",
    )
    same(
        fn(x, w, a, torch.zeros_like(b), 6),
        x @ w.T,
        "At installation, zero B must give the old predictions.",
    )
    return "Only the correction is scaled and installation leaves the base unchanged."


def first_grad(fn):
    x, w = torch.randn(4, 5), torch.randn(3, 5)
    a, b = torch.randn(2, 5, requires_grad=True), torch.zeros(3, 2, requires_grad=True)
    dy = torch.randn(4, 3)
    z = x @ w.T + 2.5 * (x @ a.T @ b.T)
    ref = torch.autograd.grad(z, (a, b), dy)
    result = fn(x, a, b, dy, 5)
    for got, want in zip(result, ref, strict=True):
        same(
            got,
            want,
            "On the first step dA is zero but dB can change. Sum contributions over rows.",
        )
    c = torch.randn_like(b, requires_grad=True)
    z = x @ w.T + 2.5 * x @ a.T @ c.T
    for got, want in zip(
        fn(x, a, c, dy, 5), torch.autograd.grad(z, (a, c), dy), strict=True
    ):
        same(got, want, "After B changes, information must flow through both factors.")
    return "The first-step asymmetry and both later gradients match differentiation."


def merge(fn):
    x = torch.randn(2, 4, 5)
    w, a, b = torch.randn(3, 5), torch.randn(2, 5), torch.randn(3, 2)
    old = w.clone()
    out = fn(w, a, b, 1)
    same(
        x @ out.T,
        x @ old.T + 0.5 * (x @ a.T) @ b.T,
        "Use B times A in weight coordinates.",
    )
    same(w, old, "Leave the original base available to compare or unload.")
    return "The merged map reproduces the adapter on fresh rows without modifying the base."


def dpo(fn):
    win, lose, rw, rl = [torch.randn(4, requires_grad=True) for _ in range(4)]
    loss = fn(win, lose, rw, rl, 0.3)
    ref = F.softplus(-0.3 * ((win - lose) - (rw - rl).detach())).mean()
    same(
        loss,
        ref,
        "Reference-adjust both full log probabilities and apply the logistic loss per pair.",
    )
    grads = torch.autograd.grad(loss, (win, lose, rw, rl), allow_unused=True)
    assert (grads[0] < 0).all() and (grads[1] > 0).all(), (
        "A higher chosen log probability should reduce loss."
    )
    assert grads[2] is None and grads[3] is None, (
        "The reference is frozen. Detach its scores."
    )
    return "The winning and losing scores receive opposite gradients and the reference none."


def odds(fn):
    w, l = torch.tensor([-5.0, -1.0]), torch.tensor([-7.0, -4.0])
    a, b = torch.tensor([-4.0, -2.0]), torch.tensor([-5.0, -2.0])
    same(
        fn(w, l, a, b),
        torch.tensor([1.0, 3.0]),
        "Subtract reference log odds. The chosen reply can become less likely in absolute terms.",
    )
    same(
        fn(w, l, w, l),
        torch.zeros_like(w),
        "Identical policies give no relative advantage.",
    )
    return (
        "Absolute likelihood and pairwise preference can move in opposite directions."
    )


def slope(fn):
    m = torch.tensor([-20.0, 0.0, 3.0, 100.0], requires_grad=True)
    y = -F.logsigmoid(m * 0.4)
    ref = torch.autograd.grad(y.sum(), m)[0]
    same(
        fn(m.detach(), 0.4),
        ref,
        "Differentiate through beta once. At zero the derivative is minus beta over two.",
    )
    same(
        fn(torch.tensor([-1e4, 1e4]), 0.4),
        torch.tensor([-0.4, 0.0]),
        "Use a stable sigmoid for extreme margins.",
    )
    return (
        "A badly reversed preference gets a large correction and an easy one saturates."
    )


def group_adv(fn):
    r = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    y = fn(r)
    d = math.sqrt(3)
    same(
        y,
        torch.tensor(
            [[d, -1 / d, -1 / d, -1 / d], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
        ),
        "Centre and use population standard deviation within each prompt. Constant groups should give zero.",
    )
    same(
        fn(r + torch.tensor([[3.0], [2.0], [7.0]])),
        y,
        "Each prompt has its own baseline.",
    )
    return "One success stands out against three misses. Identical rewards give no ranking."


def ppo(fn):
    ratios = torch.tensor([1.6, 0.5, 1.6, 0.5])
    advantage = torch.tensor([1.0, 1.0, -1.0, -1.0])
    old = torch.full_like(ratios, -2.0, requires_grad=True)
    now = (ratios.log() + old.detach()).requires_grad_(True)
    out = fn(now, old, advantage, 0.2)
    same(
        out,
        torch.tensor([1.2, 0.5, -1.6, -0.8]),
        "Multiply by the signed advantage before taking the minimum.",
    )
    dx, dy = torch.autograd.grad(out.sum(), (now, old), allow_unused=True)
    assert dy is None, "The behaviour policy that sampled these actions is fixed."
    same(
        dx,
        torch.tensor([0.0, 0.5, -1.6, 0.0]),
        "A clipped gain stops giving further incentive in that direction.",
    )
    return "Positive and negative advantages clip on opposite sides. The sampling scores are fixed."


def kl(fn):
    p = torch.tensor([[0.9, 0.1], [0.25, 0.75]])
    q = torch.tensor([[0.6, 0.4], [0.25, 0.75]])
    ref = torch.distributions.kl_divergence(
        torch.distributions.Categorical(p), torch.distributions.Categorical(q)
    )
    same(
        fn(p.log(), q.log()),
        ref,
        "Weight log ratios with the current probabilities and sum over actions.",
    )
    same(
        fn(p.log(), p.log()),
        torch.zeros(2),
        "Equal distributions have zero divergence.",
    )
    return "The exact divergence is directional and vanishes for identical policies."


def final_row(fn):
    for sizes in ([4, 2, 5], [1, 1, 2, 1], [2, 3]):
        lens = torch.tensor(sizes)
        x = torch.randn(len(sizes), max(sizes) + 2, 7)
        ref = torch.stack([row[n - 1] for row, n in zip(x, sizes, strict=True)])
        same(
            fn(x, lens),
            ref,
            "Pair each example index with the position of its last real input.",
        )
        for row, n in zip(x, sizes, strict=True):
            row[n:] = 1e4
        same(fn(x, lens), ref, "Changing padded positions cannot change a prediction.")
    return "Each example contributes its own final prompt row. Even extreme padding values have no effect."


def contract(fn):
    replies = [
        (6, 12, "18 tickets"),
        (1, 3, "4 tickets!"),
        (2, 7, None),
        (1, 7, "total 8"),
        (4, 2, "7 tickets"),
    ]
    assert tuple(fn(replies)) == (4, 2, 1), (
        "Count a stopped but incorrect reply separately from failure to stop."
    )
    extra = [
        (6, 12, "018 tickets"),
        (2, 2, "4 tickets again"),
        (3, 4, ""),
        (12, 3, "15 tickets"),
        (1, 2, None),
    ]
    assert tuple(fn(extra)) == (4, 2, 1), (
        "Only an exact decimal spelling earns credit. Empty text can still have stopped."
    )
    assert tuple(fn([(2, 3, None)])) == (0, 0, 0), (
        "A missing stop cannot count as a completed answer."
    )
    return "Timeouts, malformed answers, leading zeros and wrong totals stay distinct."


def paired_runs(fn):
    rows = [
        {"seed": 11, "lr": 0.1, "rank": 0, "exact": 10},
        {"seed": 13, "lr": 0.1, "rank": 8, "exact": 8},
        {"seed": 11, "lr": 0.01, "rank": 8, "exact": 5},
        {"seed": 13, "lr": 0.1, "rank": 0, "exact": 3},
        {"seed": 11, "lr": 0.1, "rank": 8, "exact": 8},
        {"seed": 11, "lr": 0.01, "rank": 0, "exact": 4},
    ]
    assert fn(rows) == {(11, 0.1): -2, (13, 0.1): 5, (11, 0.01): 1}, (
        "Match on both seed and rate. Subtract full from adapter in each pair."
    )
    for table in [rows[:-1], rows + [rows[0]]]:
        try:
            fn(table)
        except ValueError:
            continue
        raise AssertionError(
            "Guard repeated settings and missing partners before comparing."
        )
    return (
        "Each contrast uses one pair of runs, even when the rows arrive out of order."
    )
