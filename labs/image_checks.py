"""Stage 7. Test the scientific claim as well as the tensor dimensions."""

import math

import torch

from . import images
from .practice import same


def ink(fn):
    # Bayes by direct likelihoods, including unequal priors.
    for p, sd in [(0.5, 1.0), (0.2, 0.5), (0.8, 1.7)]:
        y = torch.tensor([-1.0, 0.0, 1.0, 2.0])
        left = (1 - p) * torch.exp(-0.5 * ((y + 1) / sd) ** 2)
        right = p * torch.exp(-0.5 * ((y - 1) / sd) ** 2)
        same(
            fn(y, p, sd),
            (right - left) / (right + left),
            "At y=0 recover the prior mean. Else weight both alternatives by their likelihoods.",
        )
    same(
        fn(torch.tensor([-500.0, 500.0]), 0.5, 0.1),
        torch.tensor([-1.0, 1.0]),
        "Use log odds. Two tiny likelihoods can both round to zero.",
    )
    return "The halfway observation keeps the prior. Decisive evidence saturates."


def diagonal(fn):
    m = torch.randn(3, 2, 3, 5, dtype=torch.double, requires_grad=True)
    v = torch.randn_like(m)
    q = torch.distributions.Normal(m, (v / 2).exp())
    p = torch.distributions.Normal(torch.zeros_like(m), torch.ones_like(m))
    expected = torch.distributions.kl_divergence(q, p).flatten(1).sum(1)
    actual = fn(m, v)
    same(
        actual,
        expected,
        "The latent coordinates contribute additively. Keep examples separate.",
    )
    same(
        torch.autograd.grad(actual.sum(), m)[0],
        m,
        "Each mean contributes half its square.",
    )
    same(fn(m * 0, v * 0), torch.zeros(3), "A standard normal has zero KL to itself.")
    return "Diagonal Gaussian KL sums over channels and both spatial axes."


def code_budget(fn):
    for s, c, p, answers in [
        (4, 4, 1, (64, 16, 256)),
        (7, 4, 1, (196, 49, 2401)),
        (6, 3, 2, (108, 9, 81)),
        (4, 2, 1, (32, 16, 256)),
        (8, 4, 4, (256, 4, 16)),
    ]:
        same(
            fn(s, c, p),
            answers,
            "Features live inside a patch. Only its location adds a token.",
        )
    return "A narrow code can halve storage while leaving the number of attention pairs unchanged."


def corrupt(fn):
    x = torch.randn(4, 3, 2, 4)
    z = torch.randn_like(x)
    t = torch.tensor([0.0, 1.0, 0.25, 0.5])
    h, target = fn(x, z, t)
    ref = torch.stack(
        [
            a * math.sin(float(c) * math.pi / 2) + b * math.cos(float(c) * math.pi / 2)
            for a, b, c in zip(x, z, t, strict=True)
        ]
    )
    same(
        h,
        ref,
        "At zero each image is pure noise. A time belongs to an example, never a column.",
    )
    same(
        target, z, "This model is asked for the noise that actually produced its input."
    )
    return "Each image has one time and its own entire noise image."


def jump(fn):
    for t, u in [(0.2, 0.5), (0.6, 0.81), (0.4, 1.0)]:
        a, b = images.coefficients(torch.tensor(t, dtype=torch.double))
        c, d = images.coefficients(torch.tensor(u, dtype=torch.double))
        x = torch.randn(2, 1, 3, 5, dtype=torch.double)
        noise = torch.randn_like(x)
        fresh = torch.randn_like(x)
        for eta in (0.0, 1.0, 0.5):
            actual = fn(a * x + b * noise, noise, a, b, c, d, eta, fresh)
            sd = eta * d / b * (1 - (a / c) ** 2).sqrt()
            expected = c * x + (d**2 - sd**2).clamp_min(0).sqrt() * noise + sd * fresh
            same(
                actual,
                expected,
                "An oracle recovers x exactly at the last step. Before that, split the remaining variance.",
            )
    return "Both limits work, including the clean endpoint and a non-adjacent jump."


def cfg(fn):
    free = torch.randn(4, 3)
    asked = torch.randn_like(free)
    for w, ans in [
        (0, free),
        (1, asked),
        (2, 2 * asked - free),
        (0.5, (asked + free) / 2),
    ]:
        same(
            fn(free, asked, w),
            ans,
            "This convention uses w=1 for the ordinary conditional prediction.",
        )
        same(
            fn(asked, asked, w), asked, "Equal predictions leave no guidance direction."
        )
    return (
        "Extrapolation doubles the difference from the empty request at strength two."
    )


def heat(fn):
    for r in (0.0, 0.7, 3.0):
        y = torch.tensor([-0.8, 0.0, 0.6], dtype=torch.double)
        expected = y / (2 * (1 + r))
        same(
            fn(y, r),
            expected,
            "A widening bell must carry points away from zero. Check the one-half.",
        )
        v = fn(y, r)
        same(2 * (1 + r) * v, y, "The flow must increase the variance at unit rate.")
    return "Outward drift and the derivative of the variance agree."


def velocity(fn):
    t = torch.tensor([0.15, 0.3, 0.55, 0.8], dtype=torch.double)
    y = torch.randn(4, 2, dtype=torch.double)
    # A two-point mixture with unequal masses. Calculate E[X | y] by Bayes.
    x = torch.tensor([[-1.0, 0.0], [1.0, 0.5]], dtype=torch.double)
    z = (y[:, None] - t[:, None, None] * x[None]) / (1 - t[:, None, None])
    logw = (
        -0.5 * z.square().sum(-1) + torch.tensor([0.7, 0.3], dtype=torch.double).log()
    )
    w = logw.softmax(-1)
    eps = (w[..., None] * z).sum(1)
    truth = (w[..., None] * (x[None] - z)).sum(1)
    same(
        fn(y, t, eps),
        truth,
        "First recover the conditional mean of X. Then subtract the conditional mean of Z.",
    )
    return (
        "On a mixture, two possible paths combine with their posterior probabilities."
    )


def heun(fn):
    calls = []

    def drift(x, t):
        calls.append((x.clone(), t.clone()))
        return x * t[:, None] + 1.0

    x = torch.tensor([[1.0, -3.0], [2.0, 1.0]])
    before = x.clone()
    t = torch.tensor([0.2, 0.4])
    dt = 0.15
    first = x * t[:, None] + 1.0
    proposal = x + dt * first
    second = proposal * (t + dt)[:, None] + 1.0
    result = fn(drift, x, t, dt)
    if len(calls) != 2:
        raise AssertionError("Heun uses just two function evaluations per step.")
    same(x, before, "Keep the starting point for the final update.")
    same(calls[1][0], proposal, "Take the second slope at the predicted endpoint.")
    same(calls[1][1], t + dt, "Advance the clock as well as the state.")
    same(
        result,
        x + dt * (first + second) / 2,
        "Average slopes, then advance from the original state.",
    )
    return (
        "Two slopes, two states and two times. The correction starts at the old state."
    )


def cross(fn):
    q = torch.randn(2, 3, 4, dtype=torch.double)
    k = torch.randn(2, 5, 4, dtype=torch.double)
    v = torch.randn(2, 5, 7, dtype=torch.double)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q[:, None], k[:, None], v[:, None]
    )[:, 0]
    got = fn(q, k, v)
    same(
        got,
        ref,
        "Each patch has a separate distribution over words. Scale by the square root of key width.",
    )
    same(
        fn(0 * q, k, v),
        v.mean(1, keepdim=True).expand(-1, q.size(1), -1),
        "A blank query makes every word equally likely.",
    )
    same(
        fn(q, k.flip(1), v.flip(1)),
        ref,
        "Reordering whole key–value pairs cannot change the weighted sum.",
    )
    return "Blank queries average all words. Swapping complete word rows preserves the result."


def text_mass(fn):
    for a, b in [(4, 2), (1, 1), (6, 1)]:
        x = torch.randn(2, 3, a)
        txt = torch.randn(2, 3, b)
        expected = torch.cat((x, txt), -1).softmax(-1)[..., a:].sum(-1)
        same(
            fn(x, txt),
            expected,
            "All words share a single denominator with all image patches.",
        )
        same(
            fn(x + 1000, txt + 1000),
            expected,
            "Large common shifts cancel. Use softmax or logsumexp.",
            atol=6e-5,
        )
        same(
            fn(0 * x, 0 * txt),
            torch.full((2, 3), b / (a + b)),
            "Equal scores give each token the same share. Their groups can differ in size.",
        )
    return "Token count changes the text share even when every logit is identical."


def clock(fn):
    for angle in (0.0, 0.5, -0.8, math.pi / 2):
        q = torch.tensor([[2.0, 1.0], [-1.0, 3.0]], dtype=torch.double)
        k = torch.tensor([[2.0, -3.0], [0.0, 2.0]], dtype=torch.double)
        s, c = math.sin(angle), math.cos(angle)
        rot = torch.tensor([[c, -s], [s, c]], dtype=q.dtype)
        a, b = fn(q, k, angle)
        same(
            a, (q * k).sum(-1), "Two equally rotated vectors retain their dot product."
        )
        same(
            b,
            ((q @ rot.T) * k).sum(-1),
            "The text key stays fixed. Rotate the query anticlockwise in radians.",
        )
    return "The image–image score loses the common angle. A text key can reveal it."


def temporal(fn):
    a = torch.arange(2 * 3 * 9, dtype=torch.float32).reshape(2, 3, 9)
    for stride in (1, 2, 4):
        expected = torch.stack(
            [a[..., 0]]
            + [a[..., i + 1 : i + 1 + stride].mean(-1) for i in range(0, 8, stride)],
            dim=-1,
        )
        same(
            fn(a, stride),
            expected,
            "Retain the anchor separately. Each later timestamp ends its group.",
        )
        later = a.clone()
        later[..., 5:] += 99
        kept = 1 + 4 // stride
        same(
            fn(later, stride)[..., :kept],
            expected[..., :kept],
            "A future change cannot affect a code assigned to frame four or earlier.",
        )
    same(fn(a[..., :1], 2), a[..., :1], "A still image has only the anchor.")
    return "The anchor survives even for one frame. No code reads beyond its timestamp."


def tubes(fn):
    x = torch.arange(2 * 3 * 4 * 6 * 6).reshape(2, 3, 4, 6, 6)
    for patch in ((1, 2, 2), (2, 3, 2), (2, 1, 3)):
        t, h, w = patch
        ans = torch.stack(
            [
                x[:, :, i : i + t, j : j + h, k : k + w].flatten(1)
                for i in range(0, 4, t)
                for j in range(0, 6, h)
                for k in range(0, 6, w)
            ],
            1,
        )
        same(
            fn(x, patch),
            ans,
            "Time varies slowest across tokens. Inside one block, columns run fastest.",
        )
    return "Every element of every tube agrees with explicit slicing, including non-square patches."


def movie_cost(fn):
    for f, h, w, n in [
        (81, 720, 1280, 75600),
        (1, 720, 1280, 3600),
        (9, 32, 48, 18),
        (81, 480, 832, 32760),
        (5, 16, 16, 2),
    ]:
        same(
            fn(f, h, w),
            (n, n * n, 2 * n * n),
            "A still image has one latent frame. Count two bytes per score per head.",
        )
    try:
        fn(80, 720, 1280)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "The remainder needs a padding or cropping decision. Raise ValueError for 80."
        )
    return (
        "A 21-fold increase in latent frames produces 441 times as many score entries."
    )


def travel(fn):
    x = torch.tensor(
        [
            [[1.0, 2.0], [2.0, 2.0], [5.0, 1.0]],
            [[3.0, 0.0], [3.0, 2.0], [3.0, 4.0]],
            [[2.0, 3.0], [2.0, 3.0], [2.0, 3.0]],
        ]
    )
    d = torch.tensor([[1.0, 0.0], [0.0, -1.0], [1.0, 0.0]])
    same(
        fn(x, d),
        torch.tensor([4.0, -4.0, 0.0]),
        "Motion opposite the request must score negatively.",
    )
    same(
        fn(x.flip(1), d),
        -fn(x, d),
        "Time reversal should reverse the signed displacement.",
    )
    same(
        fn(x + 12, d),
        fn(x, d),
        "Displacement should not depend on where the disc started.",
    )
    return "Translations cancel. Time reversal negates motion. A stationary clip scores zero."


def secant(fn):
    x = torch.tensor([[0.0, 1.0], [3.0, 1.0]], dtype=torch.double)
    calls = []

    def teacher(y, t):
        calls.append(t.clone())
        return y.square() * 0.2 - t[:, None]

    t = torch.tensor([0.25, 0.5], dtype=torch.double)
    h = 0.125
    v = fn(teacher, x, t, h)
    if len(calls) != 2:
        raise AssertionError("Make exactly two teacher evaluations.")
    mid = x + h * (0.2 * x**2 - t[:, None])
    last = mid + h * (0.2 * mid**2 - t[:, None] - h)
    same(
        x + 2 * h * v,
        last,
        "A student taking one step of length 2h must reach the two-step teacher endpoint.",
    )
    same(calls[1], t + h, "The second teacher evaluation is one half-step later.")
    return "Two short Euler moves match one update with the mean of their velocities."


def reflow(fn):
    z = torch.randn(4, 2, 3, 4)
    end = 2 * z + 0.5
    t = torch.tensor([0.0, 1.0, 0.5, 0.7])
    y, v = fn(z, end, t)
    same(y[0], z[0], "The reflow path must start at the original teacher noise.")
    same(y[1], end[1], "The other endpoint belongs to the same trajectory.")
    same(v, end - z, "Use each pair’s displacement over the full unit interval.")
    same(
        y + (1 - t[:, None, None, None]) * v,
        end,
        "Moving at the target velocity must land at the paired endpoint.",
    )
    return "Every sampled point and target velocity recover their own teacher endpoint."


def destination(fn):
    x = torch.randn(3, 2, 3, 3)
    t = torch.tensor([0.0, 0.25, 1.0])
    v = torch.randn_like(x, requires_grad=True)
    y = fn(x, t, v)
    same(
        y[-1],
        x[-1],
        "The endpoint boundary must hold even if the network output is untrained.",
    )
    same(y[0], x[0] + v[0], "At the noise end the network can correct the full state.")
    same(
        torch.autograd.grad(y.sum(), v)[0],
        (1 - t[:, None, None, None]).expand_as(v),
        "Scaling by remaining time changes how strongly this point trains the network.",
    )
    return (
        "The clean boundary is exact. The trainable residual loses weight close to it."
    )


def consistency(fn):
    early = torch.randn(3, 2, 3, 4, requires_grad=True)
    later = torch.randn_like(early, requires_grad=True)
    loss = fn(early, later)
    same(
        loss,
        (early - later).square().mean(),
        "Average squared discrepancy over all pixels and examples.",
    )
    a, b = torch.autograd.grad(loss, (early, later), allow_unused=True)
    same(
        a,
        2 * (early - later) / early.numel(),
        "Only the earlier estimate should move towards the later one.",
    )
    if b is not None:
        raise AssertionError(
            "The target is fixed in this update. Detach the later estimate."
        )
    return "Only the earlier call receives a gradient. The later estimate is a target."


def gaussian_1d(fn):
    for a, b in [
        (torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 3.0])),
        (torch.tensor([1.0, 2.0, 3.0]), torch.tensor([0.0, 2.0, 4.0])),
        (torch.tensor([0.0, 1.0, 1.0, 4.0]), torch.tensor([-1.0, -1.0, -1.0])),
        (torch.tensor([1.0, 2.0, 3.0]), torch.tensor([2.0, 3.0, 4.0])),
    ]:
        truth = (a.mean() - b.mean()).square() + (a.std() - b.std()).square()
        same(
            fn(a, b),
            truth,
            "Use sample standard deviations, then square their difference exactly once.",
        )
        same(
            fn(a.flip(0), b),
            truth,
            "This distance forgets how individual images were paired.",
        )
    return "Mean and spread both matter. Reordering an entire collection leaves the score unchanged."


def cosine(fn):
    x = torch.tensor([[1.0, 0.0], [2.0, 1.0], [0.0, -2.0]])
    y = torch.tensor([[-1.0, 0.0], [1.0, -2.0], [0.0, 3.0]])
    expected = torch.tensor([-1.0, 0.0, -1.0])
    same(
        fn(x, y),
        expected,
        "Return a signed cosine for each corresponding image and caption.",
    )
    same(
        fn(x, x * 3),
        torch.ones(3),
        "Normalise each embedding separately. Magnitude cancels.",
    )
    same(
        fn(x, y.flip(0)),
        torch.tensor([0.0, 0.0, 0.0]),
        "Match rows by index before averaging.",
    )
    return "Aligned, orthogonal and opposing vectors give 1, 0 and -1."


def clusters(fn):
    ids = torch.tensor([2, 0, 1, 2, 2, 0, 2])
    a = torch.tensor([1.0, 1.0, 2.0, 1.0, 1.0, 0.0, 0.0])
    b = torch.tensor([1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0])
    same(
        fn(a, b, ids),
        torch.tensor([0.5, 0.0, 0.25]),
        "Make one paired difference per group, ordered by group ID. Repeats stay together.",
    )
    same(
        fn(a.repeat(2), b.repeat(2), ids.repeat(2)),
        torch.tensor([0.5, 0.0, 0.25]),
        "Duplicating every row should leave the per-group effect unchanged.",
    )
    return "Each independent group gets a single vote, even when its number of rows differs."


def wilson(fn):
    for k, n, ans in [
        (6, 10, (0.3126695, 0.8318197)),
        (0, 20, (0.0, 0.1611252)),
        (20, 20, (0.8388748, 1.0)),
        (50, 100, (0.4038298, 0.5961702)),
    ]:
        same(
            fn(k, n),
            ans,
            "Use 1.96 and the Wilson denominator. An extreme count should retain uncertainty.",
            atol=3e-5,
        )
    return "Even an unbeaten model has a lower bound below one."


def pair_id(fn):
    from . import scenes

    for a, b in [(0, 4), (0, 0), (5, 11), (4, 6)]:
        keys = [
            fn(row)
            for row in (
                scenes.caption(a, b),
                scenes.caption(a, b, "right"),
                scenes.caption(b, a),
            )
        ]
        if any(k != (a, b) for k in keys):
            raise AssertionError(
                "Use the sorted pair of object IDs. Keep repeated objects and both phrasings."
            )
    groups = [{fn(c) for c in scenes.captions(s)} for s in ("train", "dev", "test")]
    if (
        sum(map(len, groups)) != len(set.union(*groups))
        or len(set.union(*groups)) != 78
    ):
        raise AssertionError("Each unordered pair belongs to precisely one partition.")
    return "All 78 object pairs are disjoint across train, development and test."


def joint_block(fn):
    from . import canvas

    net = canvas.reference()
    for block in net.blocks:
        x = torch.randn(3, 8, net.cfg.width, requires_grad=True)
        c = torch.randn(3, net.cfg.width)
        predicted = fn(block, x, c)
        truth = block(x, None, c, None)
        same(
            predicted,
            truth,
            "Use the second normalisation on the updated residual. Broadcast shifts and gates across tokens.",
        )
        a = torch.autograd.grad(predicted.square().mean(), x)[0]
        b = torch.autograd.grad(truth.square().mean(), x)[0]
        same(a, b, "Keep both residual paths differentiable.")
    return "All three trained blocks agree, including gradients through the two residual additions."


def joint_field(fn):
    from . import canvas, scenes

    m = canvas.reference()
    x = torch.randn(2, 3, 16, 16)
    t = torch.tensor([0.13, 0.83])
    ids = scenes.ids(
        ["red circle left of blue square", "blue square left of red circle"]
    )
    for words in (ids, ids.flip(0), torch.zeros_like(ids)):
        same(
            fn(m, x, t, words),
            m(x, t, words),
            "Assemble image tokens before the text. Read only image positions after the final clock modulation.",
            atol=8e-6,
        )
    return "The trained field agrees for both assignments and for empty captions."


def caption_loss(fn):
    from . import canvas, scenes

    net = canvas.reference()
    words = scenes.ids(scenes.captions("train")[:3])
    z = torch.randn(3, 3, 16, 16)
    x = torch.randn_like(z)
    t = torch.tensor([0.0, 0.5, 1.0])
    h = (1 - t[:, None, None, None]) * z + t[:, None, None, None] * x
    expected = torch.nn.functional.mse_loss(net(h, t, words), x - z)
    same(
        fn(net, x, words, z, t),
        expected,
        "A single clock per scene. Predict clean minus start, then average over images, channels and both sides.",
    )
    same(
        fn(
            net,
            x.repeat(2, 1, 1, 1),
            words.repeat(2, 1),
            z.repeat(2, 1, 1, 1),
            t.repeat(2),
        ),
        expected,
        "Repeating the whole batch must leave the mean loss unchanged.",
    )
    return "The endpoint target, caption pairing and loss scale agree even if the batch is duplicated."


def advance(fn):
    # The two derivatives form one vector. Clipping parameters separately changes it.
    model = torch.nn.Linear(1, 1)
    average = torch.nn.Linear(1, 1).requires_grad_(False)
    opt = torch.optim.SGD(model.parameters(), lr=0.2)
    with torch.no_grad():
        model.weight.fill_(2)
        model.bias.fill_(0)
        average.load_state_dict(model.state_dict())
        model.weight.grad = torch.full_like(model.weight, -7.0)
    w = torch.tensor([2.0, 0.0])
    a = w.clone()
    for share, slope in [(0.25, [4.0, 0.0]), (0.5, [3.0, 4.0]), (1.0, [0.0, -0.5])]:
        grad = torch.tensor(slope)
        loss = (model.weight * grad[0] + model.bias * grad[1]).sum()
        fn(model, average, opt, loss, share)
        w -= 0.2 * grad / grad.norm().clamp_min(1)
        a = (1 - share) * a + share * w
        for live, avg, expected, smooth in zip(
            model.parameters(), average.parameters(), w, a, strict=True
        ):
            same(
                live.detach().reshape(()),
                expected,
                "Clear old derivatives. Clip the joint gradient to length at most one before stepping.",
            )
            same(
                avg.detach().reshape(()),
                smooth,
                "Use the new weight. The share is the fraction of the distance to move towards it.",
            )
            if avg.requires_grad or avg.grad_fn is not None:
                raise AssertionError("Keep the sampler outside the gradient graph.")
    return "Old gradients, joint clipping and the order of the two updates all agree."


def generate(fn):
    z = torch.tensor([[1.0, 2.0], [0.0, 1.0]])
    ids = torch.tensor([[1, 3], [7, 4]])
    for steps in (1, 3, 5):
        times = []

        def field(h, t, c, times=times):
            same(c, ids, "Use the original caption throughout sampling.")
            times.append(t.clone())
            return h + t[:, None] * c

        expected = z.clone()
        for i in range(steps):
            expected = expected + (expected + i / steps * ids) / steps
        got = fn(field, z, ids, steps)
        same(
            got,
            expected,
            "Each velocity is multiplied by the time increment before adding it.",
        )
        same(
            torch.stack(times),
            torch.arange(steps)[:, None].expand(-1, len(z)) / steps,
            "Euler queries left endpoints. The final query precedes t=1.",
        )
    return "The caption, current state, step length and clock all agree for one, three and five steps."


def cache_bytes(fn):
    for n, l, d, sites in [
        (1, 128, 2560, [128]),
        (2, 64, 32, [256]),
        (1000, 77, 7680, [128, 256]),
    ]:
        text = n * l * d * 2
        codes = sum(n * 2 * (side // 16) ** 2 * 128 for side in sites)
        same(
            fn(n, l, d, sites),
            (codes, text),
            "One caption cache is shared across resolutions. Report the total in bytes.",
        )
    return (
        "One 128-token, 2,560-wide caption uses 640 KiB, shared by the two image grids."
    )


def pack_codes(fn):
    z = torch.arange(2 * 3 * 6 * 4).reshape(2, 3, 6, 4)
    target = torch.nn.functional.pixel_unshuffle(z, 2)
    same(
        fn(z),
        target,
        "Rows and columns inside a 2x2 block become adjacent channels. Test a non-square grid.",
    )
    return "The channel order agrees with the packed VAE format. The original grid is recoverable."


def clocks(fn):
    y = torch.randn(3, 2, 5, 3)
    z = torch.randn_like(y)
    sigma = torch.tensor([0.1, 0.9, 0.5])
    t, v = fn(sigma, z - y)
    same(t, 1 - sigma, "Convert the noise coefficient to data time.")
    same(v, y - z, "Reversing the clock negates the target velocity.")
    h = 0.04
    s = sigma[:, None, None, None]
    old = (1 - s) * y + s * z
    expected = (1 - s + h) * y + (s - h) * z
    same(
        old + h * v,
        expected,
        "Step towards data in both clocks. Do not reverse the displacement twice.",
    )
    return "The same step advances by h in data time and retreats by h in noise time."


def training_cost(fn):
    for examples, epochs, batch, hz, expected in [
        (100, 1, 8, 10, (13, 10.4)),
        (16, 2, 8, 8, (4, 4.0)),
        (1000, 3, 64, 128, (47, 23.5)),
    ]:
        steps, duration = fn(examples, epochs, batch, hz)
        same(
            steps,
            expected[0],
            "Round the total example budget up to whole minibatches.",
        )
        same(duration, expected[1], "The rate measures examples per second.")
    return "Round updates first. Allow separately for validation, checkpointing and drawing images."
