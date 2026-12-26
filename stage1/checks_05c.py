"""Experiments for 05c. Run them after making a prediction in the notebook."""

import torch
from torch.nn import functional as F


def _t(values):
    return torch.as_tensor(values, dtype=torch.float64)


def _ready(reason, *answers):
    if any(
        x is None or x is ... or (isinstance(x, str) and not x.strip()) for x in answers
    ):
        print("Fill in your predictions above, then run the two cells together.")
        return False
    if not isinstance(reason, str) or not reason.strip():
        print("First write a line about why you expect that result. A guess is fine.")
        return False
    return True


def _show(t):
    if t.ndim:
        return "[" + ", ".join(_show(v) for v in t) + "]"
    return "0" if abs(t.item()) < 1e-10 else f"{t.item():.4g}"


def _compare(*rows):
    """Show the first prediction beside the measurement, even on a miss."""
    print(f"{'':9} {'Quantity':19} {'You predicted':27} Measured")
    for name, answer, measured in rows:
        expected = _t(measured)
        try:
            actual = _t(answer)
        except (RuntimeError, TypeError, ValueError):
            print(f"Check    {name}: enter a number or a list of numbers.")
            continue
        ok = actual.shape == expected.shape and torch.allclose(
            actual, expected, atol=5e-4
        )
        mark = "Match" if ok else "Revisit"
        print(f"{mark:9} {name:19} {_show(actual):27} {_show(expected)}")
    print()


def _slope(f, at=0.0, h=1e-5):
    return (f(at + h) - f(at - h)) / (2 * h)


def scale(term_changes, slope_3, slope_5, reason):
    if not _ready(reason, term_changes, slope_3, slope_5):
        return

    def terms(s, q):
        return _t([3, q]) * _t([2 * s, -2 * s])

    rates = {q: _slope(lambda s, q=q: terms(s, q), at=0.5) for q in (1, 3, 5)}
    _compare(
        ("Changes for q = 3", term_changes, terms(0.51, 3) - terms(0.50, 3)),
        ("Slope for q = 3", slope_3, rates[3].sum()),
        ("Slope for q = 5", slope_5, rates[5].sum()),
    )
    print(" q      first slope    second slope    total")
    for q, (a, b) in rates.items():
        print(
            f" {q}          {a:+3.0f}             {b:+3.0f}         {_show(a + b):>3}"
        )
    print(
        "Both outputs moved. Equal weights cancel the opposite motions.\n"
        "At q = 5 the second term outweighs the first, so increasing s lowers L."
    )


def weight(out_changes, weight_slope, reason):
    if not _ready(reason, out_changes, weight_slope):
        return
    x = _t([[1, 2], [3, -1]])
    w = _t([[2, -1], [4, 3]])
    dout = _t([[3, -2], [5, 4]])
    dw = _t([[0, 0], [1, 0]])
    movement = x @ (w + 0.01 * dw) - x @ w
    measured = _slope(lambda h: ((x @ (w + h * dw)) * dout).sum())
    _compare(
        ("Change in out", out_changes, movement),
        ("Slope for W[1, 0]", weight_slope, measured),
    )
    print("Only column 0 uses that weight. The two changes in loss are")
    print(f"  example 0     3 × (+0.02) = {float(movement[0, 0] * dout[0, 0]):+.2f}")
    print(f"  example 1     5 × (-0.01) = {float(movement[1, 0] * dout[1, 0]):+.2f}")
    print("Their sum is +0.01 for a +0.01 nudge. Both examples used the same weight.")


def softmax(first_p, first_q, rule, reason):
    if not _ready(reason, first_p, first_q, rule):
        return
    counts = _t([[3, 1], [5, 3]])
    p = counts / counts.sum(0, keepdim=True)
    q = counts / counts.sum(1, keepdim=True)
    _compare(("New P[0, 0]", first_p, p[0, 0]), ("New Q[0, 0]", first_q, q[0, 0]))
    print("Match" if str(rule).strip().upper() == "Q" else "Revisit", "· Choose Q.")
    print(
        "P uses 3/(3+5). A different context changed row 0's prediction.\n"
        "Q uses 3/(3+1). Only the letters within row 0 compete.\n"
    )
    print(
        "Start again before the change. If letter 0 is correct for row 0,\n"
        "its loss is -log(probability of letter 0). Now nudge a logit in row 1."
    )
    z = _t([[3, 1], [1, 3]]).log().requires_grad_()
    for name, dim in (("P", 0), ("Q", 1)):
        loss_0 = -z.log_softmax(dim)[0, 0]
        grad = torch.autograd.grad(loss_0, z)[0]
        print(
            f"{name}   slope of row 0's loss for row 1's first logit = {_show(grad[1, 0])}"
        )
    print("In 05b, F.softmax(logits, dim=1) keeps those contexts independent.")


def batch(mean_slopes, sum_slopes, reason):
    if not _ready(reason, mean_slopes, sum_slopes):
        return

    def gradients(reduction):
        bias = _t(0).requires_grad_()
        logits = _t([[3, 1], [3, 1]]).log() + bias * _t([1, 0])
        loss = F.cross_entropy(logits, torch.tensor([0, 0]), reduction=reduction)
        dz, db = torch.autograd.grad(loss, (logits, bias))
        return torch.stack([dz[0, 0], db])

    _compare(
        ("Mean [logit, bias]", mean_slopes, gradients("mean")),
        ("Sum  [logit, bias]", sum_slopes, gradients("sum")),
    )
    print(
        "For the same two rows, switching from sum to mean halves both slopes\n"
        "because the whole loss is divided by 2.\n\n"
        "Now keep the mean and compare one example to two identical copies.\n"
        "Each logit's slope halves, but the bias now affects two rows. The two\n"
        "contributions add up to (-0.125) + (-0.125) = -0.25, just as before."
    )


def paths(direct, via_var, both, reason):
    if not _ready(reason, direct, via_var, both):
        return
    diff = _t([-1, 0, 1]).requires_grad_()
    inv_std = (diff.square().mean() + 1 / 3).rsqrt()
    # Cutting one of the two paths keeps the starting loss identical.
    losses = (diff[0] * inv_std.detach(), diff[0].detach() * inv_std, diff[0] * inv_std)
    a, b, total = [
        torch.autograd.grad(loss, diff, retain_graph=True)[0] for loss in losses
    ]
    _compare(("Direct", direct, a), ("Via variance", via_var, b), ("Both", both, total))
    print(
        "With the scale fixed, the loss reads only diff[0].\n"
        "Through the variance, follow diff[2] one step at a time.\n"
        "  diff[2] -> var       +2/3     from squaring 1 and averaging three terms\n"
        "  var -> inv_std       -1/2     from the inverse square root at 1\n"
        "  inv_std -> L         -1       from multiplying by diff[0]\n"
        "The product is +1/3. For diff[0], the first slope flips sign.\n"
        "Add the two routes entry by entry to recover diff.grad."
    )


def inputs(layer_loss, diff_changes, last_slope, shift_slope, reason):
    if not _ready(reason, diff_changes, last_slope, shift_slope):
        return
    x = _t([1, 2, 3]).requires_grad_()
    dx = torch.autograd.grad(layer_loss(x), x)[0]
    base = x.detach()
    step = _t([0, 0, 1])
    moved = base + 0.03 * step
    delta = (moved - moved.mean()) - (base - base.mean())
    _compare(
        ("Change in diff", diff_changes, delta),
        ("Last input", last_slope, dx[2]),
        ("Whole row", shift_slope, dx.sum()),
    )
    print("I. The mean rises by 0.01. Multiply each change in diff by its slope.")
    print("   (2/3)(-0.01) + 0(-0.01) + (1/3)(0.02) = 0.")
    print(
        "II. A common shift raises the mean by exactly the same amount.\n"
        "    Every centered value stays fixed. The slopes in dx must sum to zero."
    )
    print(f"\nPyTorch gives dx = {_show(dx)}. What happens for a finite step?")
    for name, direction in (("Last input", step), ("Whole row", torch.ones_like(base))):
        change = layer_loss(base + 0.03 * direction) - layer_loss(base)
        print(f"  {name:12}  change in loss for +0.03: {change.item():+.7f}")
    _curve(layer_loss, base, step)
    print(
        "The slope describes the tangent at zero. Moving just x[2] gives a\n"
        "horizontal tangent on a curve. A common shift leaves L exactly fixed."
    )


def _curve(layer_loss, x, step):
    """Contrast two zero slopes using actual forward evaluations."""
    import matplotlib.pyplot as plt

    h = torch.linspace(-0.3, 0.3, 121, dtype=torch.float64)
    fig, ax = plt.subplots(figsize=(7.3, 3.2), layout="constrained")
    for label, direction, color, style in (
        ("Move only x[2]", step, "#155598", "-"),
        ("Move all three", torch.ones_like(x), "#b34818", "--"),
    ):
        change = torch.stack(
            [layer_loss(x + amount * direction) - layer_loss(x) for amount in h]
        )
        ax.plot(h, change, style, lw=2.4, color=color, label=label)
    ax.set_title(
        "Same slope at zero, different effects away from zero", loc="left", pad=12
    )
    ax.axvline(0, color="#9ba7b4", lw=0.8, zorder=0)
    ax.scatter(0, 0, color="#223843", zorder=4)
    ax.set(xlabel="Nudge h", ylabel="Change in loss")
    ax.set_ylim(bottom=-0.001)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", color="#e3e8ed")
    ax.legend(loc="upper center", framealpha=1, facecolor="white", edgecolor="none")
    plt.show()
    plt.close(fig)


def transfer(mix, one_slope, all_slope, reason):
    if not _ready(reason, one_slope, all_slope):
        return
    x = _t([1, 2, 3])
    one = _slope(lambda h: mix(x + h * _t([0, 0, 1]), 3)[0])
    whole_row = _slope(lambda h: mix(x + h, 3)[0])
    _compare(("Last input", one_slope, one), ("Whole row", all_slope, whole_row))
    print(
        "Moving x[2] by h raises the mean by h/3. Output 0 loses 3 × h/3.\n"
        "Moving every entry by h leaves all deviations unchanged.\n"
        "The standalone x in the addition carries the shift straight through."
    )


def classifier(classifier_loss, d_scores, dw, dw_equal, reason):
    if not _ready(reason, d_scores, dw, dw_equal):
        return
    scores = _t([0, 0]).requires_grad_()
    dout = torch.autograd.grad(classifier_loss(scores), scores)[0]
    features, equal = _t([2, 1]), _t([2, 2])
    _compare(
        ("Upstream slopes", d_scores, dout),
        ("Weight for [2, 1]", dw, _slope(lambda w: classifier_loss(features * w))),
        ("Weight for [2, 2]", dw_equal, _slope(lambda w: classifier_loss(equal * w))),
    )
    print(
        "At w = 0 both probabilities are 0.5, but the targets disagree.\n"
        "Averaging gives the two score slopes (0.5 - 1)/2 and 0.5/2.\n"
        "With features [2, 1], the first score moves twice as far for the same h.\n"
        "The loss slope is negative, so gradient descent increases w.\n"
        "With [2, 2], the two contributions cancel. Both predictions are still 50/50."
    )
    before = classifier_loss(features * 0)
    after = classifier_loss(features * 0.01)
    print(
        f"\nWith [2, 1], moving w from 0 to 0.01 changes loss by {after - before:+.6f}."
    )
    print("Try a change without running it. What if the features were [2, 3]?")


def lookup(original, changed, reason):
    if not _ready(reason, original, changed):
        return

    def gradient(k):
        table = _t([4, 9, 2]).requires_grad_()
        a, b, c = table[[2, 0, 2]]
        return torch.autograd.grad(3 * a - 2 * b - k * c, table)[0]

    _compare(
        ("Original dC", original, gradient(3)), ("Changed dC", changed, gradient(1))
    )
    print(
        "C[1] was never read. C[2] was read twice, with weights +3 and -3.\n"
        "Changing the second weight to -1 leaves +2 at C[2].\n"
        "This is why repeated embedding lookups accumulate gradients in 05b."
    )


def _first_difference(mine, ref):
    """Return one coordinate to investigate, or None when every entry agrees."""
    if mine is None or mine is ...:
        print("Write your function above, run its cell, then run this check again.")
        return ()
    if not isinstance(mine, torch.Tensor) or mine.shape != ref.shape:
        print(
            f"Return a tensor with one gradient per input entry, shape {tuple(ref.shape)}."
        )
        return ()
    mine = mine.detach().to(ref)
    missed = (~torch.isclose(mine, ref, atol=1e-7, rtol=1e-6)).nonzero()
    if missed.numel() == 0:
        return None
    index = tuple(missed[0].tolist())
    print(
        f"Trace entry {index}. Your slope is {_show(mine[index])}. "
        f"PyTorch measures {_show(ref[index])}."
    )
    return index


def check_weights(weight_grad):
    # Start square so that dimensions alone cannot settle the transpose.
    cases = [
        ([[1, 2], [3, -1]], [[3, -2], [5, 4]]),
        ([[2, 3], [4, 5]], [[0, 1], [0, 0]]),
        ([[1, -3], [1, -3]], [[3, 1], [-3, 2]]),
        ([[1, 0, 4], [-2, 1, 0], [3, 1, 2]], [[2, 0, -1], [1, 4, 0], [0, 2, 5]]),
        ([[1, -2], [3, 0], [1, 2]], [[1, 0, 4, 2], [-1, 2, 3, 1], [2, 0, 1, 1]]),
    ]
    for values, upstream in cases:
        x, dout = _t(values), _t(upstream)
        w = x.new_zeros((x.size(1), dout.size(1)), requires_grad=True)
        ref = torch.autograd.grad(x @ w, w, dout)[0]
        index = _first_difference(weight_grad(x.clone(), dout.clone()), ref)
        if index is None:
            continue
        if index:
            k, j = index
            print(f"x = {_show(x)} and dout = {_show(dout)}")
            print(f"Nudge W[{k}, {j}]. Only output column {j} moves.")
            print(
                f"Multiply x[:, {k}] = {_show(x[:, k])} by dout[:, {j}] = {_show(dout[:, j])} "
                "one example at a time."
            )
        return
    print(
        "All four square examples and a rectangular one agree with PyTorch.\n"
        "Each W[k, j] collects one contribution from every example that used it."
    )


def check_mix(mix, mix_grad, my_test):
    if not _ready(my_test):
        return
    cases = [
        ([1, 2, 3], 3, [1, 0, 0]),
        ([4, 1, -3], 0, [2, -1, 3]),
        ([2, -2], -1, [4, -1]),
        ([1, 0, 2, 5], 2, [1, 1, 1, 1]),
        ([3, 0, -1, 1], 0.5, [2, -1, -3, 2]),
        ([2, 1, 5, -1, 4], -0.25, [3, 1, 0, -2, 2]),
    ]
    for values, gain, upstream in cases:
        x, dout = _t(values), _t(upstream)
        mine = mix_grad(x.clone(), gain, dout.clone())
        x.requires_grad_()
        ref = torch.autograd.grad(mix(x, gain), x, dout)[0]
        index = _first_difference(mine, ref)
        if index is None:
            continue
        if index:
            print(f"x = {_show(x)}, gain = {gain}, dout = {_show(dout)}")
            print(
                "Trace three routes from this input: straight through, its own deviation,\n"
                "and every output that uses the mean. Try shifting the whole row too."
            )
        return
    print(
        "All six cases agree with PyTorch. Can you explain these two cases?\n"
        "  gain = 0   leaves only x, so dx must equal dout.\n"
        "  gain = -1  copies the mean to every output. All entries of dx agree.\n"
        "For any gain, moving all inputs by h moves every output by h.\n"
        "That predicts dx.sum() == dout.sum(), up to rounding."
    )
