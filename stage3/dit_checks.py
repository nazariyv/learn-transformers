"""Feedback for Stage 3. Contains worked calculations, so try the notebooks first."""

import math

import torch
import torch.nn.functional as F


def attempt(check, *functions):
    """Run one check without hiding failures from implemented exercises."""
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(81)
            message = check(*functions)
    except NotImplementedError as error:
        if not str(error).startswith("Exercise "):
            raise
        print(f"Open · {error}")
        return False
    print(f"Agrees · {message}")
    return True


def _same(got, expected, message):
    if not isinstance(got, torch.Tensor) or got.shape != expected.shape:
        raise AssertionError(
            f"{message} Expected a tensor of shape {tuple(expected.shape)}."
        )
    torch.testing.assert_close(
        got, expected, rtol=2e-5, atol=2e-6, msg=message, check_dtype=False
    )


# 01. A sample has two coordinates. Time and the side of a dot belong to the sample.
def paint(fn):
    z = torch.tensor([[0.0, 0.0], [2.0, -2.0], [-1.0, 1.0]])
    signs = torch.tensor([-1.0, 1.0, -1.0])
    original = z.clone()
    x = fn(z, signs)
    _same(
        x,
        torch.tensor([[-2.0, 0.0], [3.0, -1.0], [-2.5, 0.5]]),
        "Shrink both coordinates. Shift only the horizontal one, using each point's own sign.",
    )
    _same(z, original, "Keep the starting noise available for comparison.")
    _same(
        fn(z, -signs)[:, 1],
        x[:, 1],
        "Changing the dot must leave the vertical coordinate alone.",
    )
    return "The sign selects a centre and each displacement has been halved."


def velocity(fn):
    times = torch.tensor([0.0, 0.25, 0.5, 1.0])
    z = torch.tensor([[0.0, 0.0], [1.0, -2.0], [-1.0, 3.0], [2.0, -4.0]])
    mu = torch.tensor([2.0, 0.0])
    offset = 2 ** (-times[:, None]) * z
    y = times[:, None] * mu + offset
    target = mu - math.log(2) * offset
    _same(
        fn(y, times),
        target,
        "Apply the contraction to the displacement from the moving centre.",
    )
    _same(
        fn(times[:, None] * mu, times),
        mu.expand_as(z),
        "A point on the moving centre should travel at its speed throughout.",
    )
    return (
        "The centre moves to the right while offsets shrink toward that moving centre."
    )


def euler(fn):
    start = torch.tensor([[1.0, -1.0], [3.0, 2.0], [0.0, 4.0]])
    saved = start.clone()

    def field(x, t):
        if t.shape != (len(x),):
            raise AssertionError(
                "Give the field one time per example, as a vector of length B."
            )
        return x + t[:, None]

    _same(fn(field, start, 1), 2 * saved, "Use the time at the start of the interval.")
    _same(
        fn(field, start, 2),
        2.25 * saved + 0.25,
        "Two half steps must use the new location and t = 1/2 on the second step.",
    )
    _same(
        start,
        saved,
        "Avoid += on the supplied starting tensor. We'll reuse the same noise.",
    )
    volume = torch.zeros(3, 1, 2, 2)
    _same(
        fn(lambda x, t: torch.ones_like(x), volume, 7),
        torch.ones_like(volume),
        "The same loop must also move a batch of images.",
    )
    return "Euler evaluates at each left endpoint and reuses its updated state."


# 02. Make a paired example and regress the velocity conditional on what is visible.
def bridge(fn):
    for shape in ((3, 2), (3, 1, 3, 3)):
        z, x = torch.randn(shape), torch.randn(shape)
        t = torch.tensor([0.0, 0.25, 1.0])
        y, v = fn(z, x, t)
        expected = torch.stack([z[0], 0.75 * z[1] + 0.25 * x[1], x[2]])
        _same(
            y,
            expected,
            "Mix within each example. Every pixel in image b has the same time t[b].",
        )
        _same(
            v,
            x - z,
            "Time runs from noise to data. Differentiate the straight line with that sign.",
        )
        _same(
            y[1] + 0.75 * v[1],
            x[1],
            "The remaining 3/4 of the displacement must reach the target.",
        )
    return "Both endpoints agree and the same velocity carries each pair along its segment."


def flow_loss(fn):
    for shape in ((5, 2), (3, 1, 2, 3)):
        pred = torch.randn(shape, requires_grad=True)
        target = torch.randn_like(pred)
        loss = fn(pred, target)
        _same(
            loss,
            F.mse_loss(pred, target),
            "Average squared errors over examples AND coordinates.",
        )
        if not loss.requires_grad:
            raise AssertionError(
                "Return the loss tensor so backward can follow it to the network."
            )
        (g,) = torch.autograd.grad(loss, pred)
        _same(
            g,
            2 * (pred - target) / pred.numel(),
            "Each coordinate contributes one slope, divided by the total number of entries.",
        )
    return "Both the value and the derivative of the mean squared error agree."


def heun(fn):
    x = torch.tensor([[1.0, -1.0], [0.0, 2.0], [3.0, 4.0]])
    _same(
        fn(lambda y, t: y, x, 2),
        (1 + 0.5 + 0.5**2 / 2) ** 2 * x,
        "Evaluate the second slope at the provisional Euler endpoint, then correct the original point.",
    )
    _same(
        fn(lambda y, t: 2 * t[:, None].expand_as(y), x, 5),
        x + 1,
        "Advance the time as well as the location. Heun integrates an affine function of time exactly.",
    )
    return "Both slopes use the right locations and times."


# 03. t is now a single scalar for a snapshot. Generation still goes from 0 to 1.
def corrupt(fn):
    x, z = torch.randn(4, 2), torch.randn(4, 2)
    _same(fn(x, z, 0.0), z, "At time zero only noise remains.")
    _same(fn(x, z, 1.0), x, "At time one recover the clean point.")
    _same(
        fn(x, z, 0.6),
        0.6 * x + 0.8 * z,
        "Here the squares of the two coefficients sum to one. The noise coefficient is positive.",
    )
    return "The endpoints and the 3–4–5 triangle at t = 0.6 agree."


def noise_score(fn):
    for t in (0.0, 0.4, 0.85):
        y, guess = torch.randn(9, 2), torch.randn(9, 2)
        z, score = fn(y, guess, t)
        scale = math.sqrt(1 - t * t)
        _same(
            t * guess + scale * z,
            y,
            "Rebuild the observation using the predicted clean point and noise.",
        )
        _same(
            score * scale**2,
            t * guess - y,
            "The score points back toward plausible points. Divide the negative residual by the variance.",
        )
    return "Predicted noise reconstructs the observation. At pure Gaussian noise the score is −y."


def ddim(fn):
    x, z = torch.randn(4, 2), torch.randn(4, 2)
    for t, u in ((0.0, 0.6), (0.6, 0.8), (0.8, 1.0)):
        y = t * x + math.sqrt(1 - t * t) * z
        expected = u * x + math.sqrt(1 - u * u) * z
        _same(
            fn(y, x, t, u),
            expected,
            "Keep the old noise estimate but use the NEW signal and noise weights.",
        )
    return "The deterministic step preserves the noise estimate and ends at the clean estimate."


def ddpm(fn):
    y, x, z = torch.randn(3, 2), torch.randn(3, 2), torch.randn(3, 2)
    _same(
        fn(y, x, 0.0, 0.6, z),
        0.6 * x + 0.8 * z,
        "At t = 0 the observation is independent of X. Only the supplied fresh noise matters.",
    )
    _same(
        fn(y, x, 0.6, 1.0, z),
        x,
        "At the last step both the old residual and the noise scale vanish.",
    )
    # t=3/5, u=4/5, so r=3/4, gain=27/64 and conditional variance=63/256.
    mean = 0.8 * x + (27 / 64) * (y - 0.6 * x)
    _same(
        fn(y, x, 0.6, 0.8, z),
        mean + math.sqrt(63 / 256) * z,
        "The new random term uses a standard deviation. Check the ratio t/u and the square root.",
    )
    return "The middle step has the conditional mean and variance. The last step adds no fresh noise."


# 04. Use explicit slices as an independent reference for the layout.
def _tiles(x, p):
    h, w = x.shape[-2:]
    return torch.stack(
        [
            x[:, :, i : i + p, j : j + p].flatten(1)
            for i in range(0, h, p)
            for j in range(0, w, p)
        ],
        dim=1,
    )


def patchify(fn):
    x = torch.arange(16).reshape(1, 1, 4, 4)
    got = fn(x, 2)
    _same(
        got,
        _tiles(x, 2),
        "The top left token contains addresses [0, 1, 4, 5]. A plain reshape reads across two patches.",
    )
    for p in (1, 2, 3):
        x = torch.randn(3, 2, 12, 6).transpose(-2, -1)
        _same(
            fn(x, p),
            _tiles(x, p),
            "Move both grid axes before channels. Visit patch columns across a row, then change row.",
        )
    return "Each token describes a square. Multiple channels and rectangular grids keep their order."


def unpatchify(fn):
    for h, w, c, p in ((4, 4, 1, 2), (6, 9, 2, 3), (3, 4, 3, 1)):
        x = torch.randn(2, c, h, w)
        tokens = _tiles(x, p)
        _same(
            fn(tokens, p, h, w),
            x,
            "Interleave grid row with local row, grid column with local column. Put channels second.",
        )
    return "Independently cut patches return to their own coordinates in every channel."


def positions(fn):
    row, col = (
        torch.randn(3, 5, requires_grad=True),
        torch.randn(2, 5, requires_grad=True),
    )
    pos = fn(row, col)
    expected = torch.stack([r + c for r in row for c in col])
    _same(
        pos,
        expected,
        "The six addresses should read (0,0), (0,1), (1,0), (1,1), (2,0), (2,1).",
    )
    if not pos.requires_grad:
        raise AssertionError(
            "Keep both tables connected to autograd so they can learn."
        )
    dr, dc = torch.autograd.grad(pos[3].sum(), (row, col))
    for grad in (dr, dc):
        target = torch.zeros_like(grad)
        target[1] = 1
        _same(
            grad, target, "For two columns, token 3 draws only on row 1 and column 1."
        )
    return "All addresses agree. A single token sends a gradient to exactly one row and one column."


def full_attention(fn):
    q = torch.zeros(1, 4, 1)
    v = torch.tensor([[[1.0], [2.0], [4.0], [9.0]]])
    _same(
        fn(q, q, v),
        torch.full_like(v, 4.0),
        "Equal scores mean every query averages all four values. Did you keep a causal mask?",
    )
    q, k, v = torch.randn(2, 5, 3), torch.randn(2, 5, 3), torch.randn(2, 5, 3)
    expected = F.scaled_dot_product_attention(q, k, v)
    _same(
        fn(q, k, v),
        expected,
        "Divide by the square root of head width. Normalise across keys for each query separately.",
    )
    return "Every query sees the whole image, with its own distribution over keys."


# 05. A zero-initialised model alone cannot tell us whether its branches work.
def modulate(fn):
    h = torch.randn(2, 3, 4, requires_grad=True)
    shift, scale = torch.randn(2, 4), torch.randn(2, 4)
    zeros = torch.zeros_like(shift)
    _same(
        fn(h, zeros, zeros),
        h,
        "Zero shift and zero scale adjustment must preserve a feature.",
    )
    expected = torch.stack([v * (1 + s) + b for v, b, s in zip(h, shift, scale)])
    _same(
        fn(h, shift, scale),
        expected,
        "Each image uses one shift and scale per feature, repeated over its patches.",
    )
    _same(
        fn(h, shift, -torch.ones_like(scale)),
        shift[:, None].expand_as(h),
        "A scale adjustment of −1 removes the input. Apply the shift last.",
    )
    return (
        "A zero adjustment is neutral and each image controls all of its own patches."
    )


def _wake_up(model):
    # Give the gates, output and scale adjustments nonzero values.
    with torch.no_grad():
        for parameter in model.parameters():
            if not torch.count_nonzero(parameter):
                parameter.normal_(0, 0.2)


def block(cls):
    layer = cls(width=8, heads=2)
    x, c = torch.randn(3, 5, 8), torch.randn(3, 8)
    _same(layer(x, c), x, "At initialisation both residual branches should be silent.")
    _wake_up(layer)
    controls = layer.controls(c)[:, None].chunk(6, dim=-1)
    b1, s1, g1, b2, s2, g2 = controls
    r = x + g1 * layer.attn(layer.norm1(x) * (1 + s1) + b1)
    expected = r + g2 * layer.mlp(layer.norm2(r) * (1 + s2) + b2)
    _same(
        layer(x, c),
        expected,
        "After opening the gates, the MLP must see the updated residual. Gate the update alone.",
    )
    return "The block preserves its input at initialisation and uses both updates when their gates open."


def dit(cls):
    from dit_layers import DiT

    for side, channels, p in ((8, 1, 2), (4, 3, 1)):
        args = {
            "side": side,
            "channels": channels,
            "p": p,
            "width": 12,
            "heads": 3,
            "depth": 2,
        }
        model = cls(**args)
        x = torch.randn(3, channels, side, side)
        t = torch.tensor([0.0, 0.25, 0.9])
        _same(
            model(x, t),
            torch.zeros_like(x),
            "The readout starts at zero. Predict a velocity.",
        )
        _wake_up(model)
        ref = DiT(**args)
        ref.load_state_dict(model.state_dict())
        c = torch.randn(3, 12)
        _same(
            model.predict(x, c),
            ref.predict(x, c),
            "Trace one patch through projection, position, every block, final modulation and readout.",
        )
        _same(
            model(x, t),
            ref(x, t),
            "The clock produces one conditioning vector per image from all eight time features.",
        )
    return "With nonzero gates and readout, every pixel gets the expected velocity on two different grids."


def pixel_objective(fn):
    from dit_layers import bridge

    x, z = torch.randn(3, 1, 4, 4), torch.randn(3, 1, 4, 4)
    t, labels = torch.tensor([0.0, 0.2, 0.8]), torch.tensor([7, 0, 3])
    state, target = bridge(z, x, t)
    prediction = torch.randn_like(x, requires_grad=True)

    def model(y, time):
        _same(y, state, "The model sees the mixture at this time.")
        _same(time, t, "Pass one time per image to the model.")
        return prediction

    loss = fn(model, x, labels, z, t, torch.rand(3))
    _same(
        loss,
        F.mse_loss(prediction, target),
        "Compare the predicted velocity with clean minus noise. Average over images and pixels.",
    )
    (g,) = torch.autograd.grad(loss, prediction)
    _same(
        g,
        2 * (prediction - target) / x.numel(),
        "Keep the computation connected to the model.",
    )
    return "Training uses noisy inputs and a separate velocity target. The loss sends the correct gradient."


# 06. Keep the null request separate from the perfectly real digit zero.
def conditional(cls):
    from dit_layers import ConditionalDiT

    dims = {"width": 12, "heads": 3, "side": 8, "p": 2, "depth": 2}
    model = cls(**dims)
    _wake_up(model)
    ref = ConditionalDiT(**dims)
    ref.load_state_dict(model.state_dict())
    x = torch.randn(1, 1, 8, 8).repeat(4, 1, 1, 1)
    t = torch.tensor([0.4, 0.4, 0.4, 0.7])
    labels = torch.tensor([0, 7, 10, 7])
    out = model(x, t, labels)
    _same(
        out,
        ref(x, t, labels),
        "Add one label embedding per image to its clock vector. Keep the special index 10 trainable.",
    )
    _same(model(x, t), ref(x, t), "An omitted request should select the null row.")
    grad = torch.autograd.grad(
        out.square().sum(), model.label.weight, allow_unused=True
    )[0]
    if grad is None or not torch.all(grad[[0, 7, 10]].abs().sum(1) > 0):
        raise AssertionError(
            "Both digit requests and the null request need a path to the loss."
        )
    return "Changing the request or the time works, and the null embedding receives a gradient."


def hide_labels(fn):
    y = torch.tensor([0, 3, 7, 2, 4, 1])
    draws = torch.tensor([0.99, 0.0, 0.1, 0.15, 0.2, 0.6])
    original = y.clone()
    _same(
        fn(y, draws),
        torch.tensor([0, 10, 10, 2, 4, 1]),
        "Hide only values strictly below 0.15. A visible zero is a real digit.",
    )
    _same(
        y,
        original,
        "Keep the original requests intact. We will need them for evaluation.",
    )
    _same(fn(y, draws, 0.0), original, "At probability zero no label should disappear.")
    _same(
        fn(y, draws, 1.0),
        torch.full_like(y, 10),
        "At probability one every request disappears.",
    )
    return "The dropout decision belongs to each example. An absent request has its own index."


def conditional_objective(fn):
    from dit_layers import bridge

    x, z = torch.randn(4, 1, 4, 4), torch.randn(4, 1, 4, 4)
    t = torch.tensor([0.8, 0.5, 0.0, 0.25])
    labels, draws = torch.tensor([7, 2, 0, 5]), torch.tensor([0.0, 0.9, 0.8, 0.05])
    y, target = bridge(z, x, t)
    pred = torch.randn_like(x, requires_grad=True)

    def model(state, times, shown):
        _same(
            state,
            y,
            "Keep the same noisy input whether the label is visible or hidden.",
        )
        _same(times, t, "Keep the original time even for hidden labels.")
        _same(
            shown,
            torch.tensor([10, 2, 0, 10]),
            "Use the supplied draws to hide some labels.",
        )
        return pred

    loss = fn(model, x, labels, z, t, draws)
    _same(
        loss,
        F.mse_loss(pred, target),
        "Hidden and visible examples both need a velocity target.",
    )
    (grad,) = torch.autograd.grad(loss, pred)
    _same(
        grad,
        2 * (pred - target) / target.numel(),
        "Do not discard gradients for missing labels.",
    )
    return "Hiding the request leaves the input image, the time, the target and its weight unchanged."


def guided(fn):
    x, t = torch.randn(3, 1, 3, 3, dtype=torch.float64), torch.tensor([0.0, 0.5, 0.91])
    labels = torch.tensor([7, 0, 3])

    def field(state, time, request):
        # Depend on every input so evaluating the second branch at a new point fails.
        v = request.float()[:, None, None, None]
        return (state + time[:, None, None, None]) * (1 + v) + v.square()

    free = field(x, t, torch.full_like(labels, 10))
    asked = field(x, t, labels)
    for s, goal in (
        (0.0, free),
        (1.0, asked),
        (0.5, (free + asked) / 2),
        (2.0, 2 * asked - free),
    ):
        _same(
            fn(field, x.clone(), t.clone(), labels.clone(), s),
            goal,
            "Use the same state and time. Strength 0 ignores the label, 1 obeys it and 2 goes beyond.",
        )
    return "The guide interpolates and extrapolates two velocities at the same point."


# 07. Use small distributions whose moments and gradients we can compute independently.
def draw_code(fn):
    mean = torch.tensor([[3.0, 2.0], [0.0, -1.0]], requires_grad=True)
    std = torch.tensor([[2.0, 0.5], [1.0, 3.0]])
    logvar = std.square().log().requires_grad_()
    noise = torch.tensor([[-1.0, 2.0], [0.5, 0.0]])
    sample = fn(mean, logvar, noise)
    _same(
        sample,
        mean + std * noise,
        "Noise multiplies the standard deviation. The encoder supplied LOG VARIANCE.",
    )
    if not sample.requires_grad:
        raise AssertionError(
            "The random draw must still depend differentiably on the encoder."
        )
    dm, dl = torch.autograd.grad(sample.sum(), (mean, logvar), allow_unused=True)
    _same(
        dm,
        torch.ones_like(mean),
        "A change of the mean moves the sample by the same amount.",
    )
    _same(
        dl, 0.5 * std * noise, "Differentiate the exponential of half the log variance."
    )
    return "The draw uses the right scale and gradients reach both encoder outputs."


def unit_kl(fn):
    from torch.distributions import Normal, kl_divergence

    zeros = torch.zeros(2, 4, 3, 3)
    _same(
        fn(zeros, zeros),
        torch.zeros(2),
        "Matching the prior exactly costs zero per image.",
    )
    mu = torch.randn(3, 2, 2, 3, requires_grad=True)
    logvar = torch.randn_like(mu, requires_grad=True)
    q = Normal(mu, (0.5 * logvar).exp())
    expected = kl_divergence(q, Normal(torch.zeros_like(mu), torch.ones_like(mu)))
    penalty = fn(mu, logvar)
    _same(
        penalty,
        expected.flatten(1).sum(1),
        "Compute KL from the encoder to the prior. Sum over every code coordinate, keeping the batch.",
    )
    dm, dl = torch.autograd.grad(penalty.sum(), (mu, logvar))
    _same(dm, mu, "The derivative of the mean penalty pulls each mean toward zero.")
    _same(
        dl,
        0.5 * (logvar.exp() - 1),
        "The variance penalty is stationary at log variance zero.",
    )
    return "The per-image KL and both derivatives agree with the diagonal Gaussian calculation."


def vae_loss(fn):
    mu = torch.randn(3, 2, 2, 2, requires_grad=True)
    logvar = torch.randn_like(mu, requires_grad=True)
    x = torch.randn(3, 1, 4, 2)

    class Probe:
        def encode(self, images):
            _same(images, x, "Give the encoder the clean image.")
            return mu, logvar

        def decode(self, code):
            return 1.5 * code.reshape_as(x)

    # Draw the reference noise without changing the next random draw made by the learner.
    with torch.random.fork_rng(devices=[]):
        eps = torch.randn_like(mu)
    recon = Probe().decode(mu + eps * (0.5 * logvar).exp())
    error = 0.5 * (recon - x).square().sum()
    kl = 0.5 * (mu.square() + logvar.exp() - logvar - 1).sum()
    expected = (error + 0.05 * kl) / len(x)
    actual = fn(Probe(), x)
    _same(
        actual,
        expected,
        "Draw fresh Gaussian noise once. Sum pixel and code terms separately, then average over images.",
    )
    if not actual.requires_grad:
        raise AssertionError("Keep the reconstruction and KL connected to the encoder.")
    got = torch.autograd.grad(actual, (mu, logvar))
    target = torch.autograd.grad(expected, (mu, logvar))
    for g, reference in zip(got, target):
        _same(
            g,
            reference,
            "Gradients from both the reconstruction and the KL must reach the encoder.",
        )
    return "The reconstruction and KL have the intended relative weight and gradients."


def channel_stats(fn):
    x = torch.randn(5, 3, 2, 4) * torch.tensor([1.0, 2.0, 4.0])[None, :, None, None]
    x[:, 1] += 10
    x[:, 2] = -3
    centre, scale = fn(x)
    by_channel = x.transpose(0, 1).flatten(1)
    expected = by_channel.mean(1)
    std = (by_channel - expected[:, None]).square().mean(1).sqrt()
    _same(
        centre,
        expected.reshape(1, 3, 1, 1),
        "Keep channels separate. Pool examples and both spatial coordinates.",
    )
    _same(
        scale,
        std.clamp_min(1e-6).reshape(1, 3, 1, 1),
        "Use population standard deviation, with a floor of 1e-6 to protect a constant channel.",
    )
    if not torch.all(scale > 0):
        raise AssertionError("A constant channel still needs a positive denominator.")
    return (
        "Each channel has its own training mean and scale, even for a constant channel."
    )


def generate(fn):
    z = torch.randn(3, 2, 2, 2)
    labels = torch.tensor([7, 0, 2])
    centre = torch.tensor([1.0, -2.0]).reshape(1, 2, 1, 1)
    scale = torch.tensor([2.0, 0.5]).reshape(1, 2, 1, 1)

    def model(x, t, request):
        return x + (t + request.float())[:, None, None, None]

    class Decoder:
        calls = 0

        def decode(self, code):
            self.calls += 1
            return 2 * code + 1

    for s in (0.0, 1.5):
        decoder = Decoder()
        got = fn(model, decoder, z.clone(), labels, centre, scale, strength=s, steps=2)
        # One half step at time zero, then one at time 1/2 with the updated state.
        label_term = (10 + s * (labels.float() - 10))[:, None, None, None]
        mid = z + 0.5 * (z + label_term)
        end = mid + 0.5 * (mid + 0.5 + label_term)
        _same(
            got,
            2 * (end * scale + centre) + 1,
            "Integrate the guided velocity in standardised units. Then undo scaling and decode once.",
        )
        if decoder.calls != 1:
            raise AssertionError(
                "Keep all solver steps in the code space and decode just the endpoint."
            )
    return "The sampler keeps the field in standardised coordinates and decodes the final code once."
