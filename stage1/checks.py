"""Check functions the notebooks call after each exercise.

Spoiler warning: these contain reference implementations. Don't read them until you've solved the exercise.
"""
import math
from itertools import pairwise

import torch
import torch.nn.functional as F


def _ok(msg):
    print(f"✅ {msg}")


def _fail(msg):
    raise AssertionError(f"❌ {msg}")


def _close(a, b, tol):
    return abs(a - b) < tol


# =============================================================================
# 01 · autograd
# =============================================================================
def ch01_num_grad(num_grad):
    g = num_grad(lambda x: 3 * x**2 - 4 * x + 5, 3.0)
    if not _close(g, 14.0, 1e-4):
        _fail(f"d/dx (3x²-4x+5) at x=3 should be 14, got {g}")
    g = num_grad(math.sin, 1.0)
    if not _close(g, math.cos(1.0), 1e-6):
        _fail(f"d/dx sin(x) at x=1 should be cos(1)={math.cos(1):.8f}, got {g}")
    g = num_grad(lambda x: x**3, 1.0)
    if not _close(g, 3.0, 1e-7):
        _fail(f"d/dx x³ at x=1: got {g}, error {abs(g - 3):.1e}. Too big: are you using the CENTRAL difference?")
    _ok("num_grad works (and is accurate to ~h², so it's the central difference)")


def ch01_mul(Value):
    a, b = Value(2.0), Value(-3.0)
    c = a * b
    if not _close(c.data, -6.0, 1e-12):
        _fail(f"2 * -3 should be -6, got {c.data}")
    c.grad = 1.0
    c._backward()
    if not (_close(a.grad, -3.0, 1e-12) and _close(b.grad, 2.0, 1e-12)):
        _fail(f"for c = a*b: dc/da should be b=-3 and dc/db should be a=2, got {a.grad}, {b.grad}")
    x = Value(3.0)
    y = x * x
    y.grad = 1.0
    y._backward()
    if not _close(x.grad, 6.0, 1e-12):
        _fail(f"y = x*x at x=3: dy/dx should be 6, got {x.grad}. Use += so both uses of x contribute.")
    _ok("multiplication forward + backward correct, including a node used twice")


def ch01_unary(Value):
    cases = [
        ("tanh", lambda v: v.tanh(), torch.tanh),
        ("exp", lambda v: v.exp(), torch.exp),
        ("relu", lambda v: v.relu(), torch.relu),
        ("x**3", lambda v: v**3, lambda t: t**3),
        ("x**-0.5", lambda v: v**-0.5, lambda t: t**-0.5),
    ]
    for name, f, ft in cases:
        for x0 in (-1.3, 0.4, 2.0):
            if name == "x**-0.5" and x0 < 0:
                continue
            x = Value(x0)
            y = f(x)
            y.grad = 1.0
            y._backward()
            xt = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
            yt = ft(xt)
            yt.backward()
            if not _close(y.data, yt.item(), 1e-9):
                _fail(f"{name} forward at x={x0}: expected {yt.item():.6f}, got {y.data:.6f}")
            if not _close(x.grad, xt.grad.item(), 1e-9):
                _fail(f"{name} backward at x={x0}: expected grad {xt.grad.item():.6f}, got {x.grad:.6f}")
    _ok("tanh, exp, relu, pow: forward + backward all match PyTorch")


def ch01_backward(Value):
    a = Value(3.0)
    b = a + a
    b.backward()
    if b.grad != 1.0:
        _fail(f"after b.backward(), b.grad should be 1.0 (dL/dL = 1), got {b.grad}. "
              "Step 2: set self.grad = 1.0 BEFORE the loop. Every _backward multiplies by out.grad, "
              "so if the top is 0, every gradient comes out 0.")
    if not _close(a.grad, 2.0, 1e-12):
        _fail(f"b = a + a: db/da should be 2, got {a.grad}")

    a, b = Value(-4.0), Value(2.0)
    c = a + b
    d = a * b + b**3
    c += c + 1
    c += 1 + c + (-a)
    d += d * 2 + (b + a).relu()
    d += 3 * d + (b - a).relu()
    e = c - d
    f = e**2
    g = f / 2.0
    g += 10.0 / f
    g.backward()

    at = torch.tensor(-4.0, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    c = at + bt
    d = at * bt + bt**3
    c = c + c + 1
    c = c + 1 + c + (-at)
    d = d + d * 2 + (bt + at).relu()
    d = d + 3 * d + (bt - at).relu()
    e = c - d
    f = e**2
    gt = f / 2.0
    gt = gt + 10.0 / f
    gt.backward()
    if not _close(g.data, gt.item(), 1e-6):
        _fail(f"forward mismatch: {g.data} vs {gt.item()}")
    if not (_close(a.grad, at.grad.item(), 1e-6) and _close(b.grad, bt.grad.item(), 1e-6)):
        _fail(f"grads mismatch: a {a.grad} vs {at.grad.item()}, b {b.grad} vs {bt.grad.item()}")
    _ok(f"backward() matches PyTorch on a 20-op expression (dg/da = {a.grad:.4f}, dg/db = {b.grad:.4f})")


def ch01_mlp(MLP, Value):
    m = MLP(3, [4, 4, 1])
    n = len(m.parameters())
    if n != 41:
        _fail(f"MLP(3, [4, 4, 1]) should have 3*4+4 + 4*4+4 + 4*1+1 = 41 parameters, got {n}")
    out = m([1.0, -2.0, 0.5])
    if not isinstance(out, Value):
        _fail(f"with one output neuron, MLP should return a single Value (not a list), got {type(out)}")
    hidden = m.layers[0]([1.0, -2.0, 0.5])
    if not (isinstance(hidden, list) and len(hidden) == 4):
        _fail("a Layer with 4 neurons should return a list of 4 Values")
    if not all(-1 <= h.data <= 1 for h in hidden):
        _fail("hidden neurons should apply tanh (outputs in [-1, 1])")
    out.backward()
    if all(p.grad == 0 for p in m.parameters()):
        _fail("after backward, parameter grads are all zero")
    _ok("Neuron / Layer / MLP work")


def ch01_moons(model, X, y):
    correct = sum((model(x).data > 0) == (yi > 0) for x, yi in zip(X, y))
    acc = correct / len(y)
    if acc < 0.95:
        _fail(f"accuracy {acc:.0%}, need ≥ 95%. Train longer, check the loss, check the update sign.")
    _ok(f"accuracy {acc:.0%}")


# =============================================================================
# 02 · bigram
# =============================================================================
def _bigram_counts(words, stoi):
    N = torch.zeros((27, 27), dtype=torch.int32)
    for w in words:
        chs = ["."] + list(w) + ["."]
        for c1, c2 in pairwise(chs):
            N[stoi[c1], stoi[c2]] += 1
    return N


def _bigram_nll(P, words, stoi):
    tot, n = 0.0, 0
    for w in words:
        chs = ["."] + list(w) + ["."]
        for c1, c2 in pairwise(chs):
            tot += -torch.log(P[stoi[c1], stoi[c2]]).item()
            n += 1
    return tot / n


def ch02_counts(N, train, stoi):
    ref = _bigram_counts(train, stoi)
    if tuple(N.shape) != (27, 27):
        _fail(f"the table should be 27x27, got {tuple(N.shape)}")
    if N.sum().item() != ref.sum().item():
        _fail(f"the table should hold {ref.sum().item()} steps in total, got {N.sum().item()}. "
              "Did you add '.' at both the start and the end of each name?")
    if not torch.equal(N.to(ref.dtype), ref):
        _fail("totals are right but some cells are wrong. Is the row the FIRST char and the column the SECOND?")
    _ok(f"{ref.sum().item()} steps counted correctly")


def ch02_probs(P, N):
    ref = (N + 1).float()
    ref = ref / ref.sum(1, keepdim=True)
    if not torch.allclose(P.float(), ref, atol=1e-6):
        if torch.allclose(P.sum(0), torch.ones(27), atol=1e-4):
            _fail("your COLUMNS sum to 1, but each ROW should. Check keepdim=True when you divide.")
        _fail("the probabilities are wrong. Did you add 1 to every count, and divide each row by its own total?")
    _ok("probabilities correct: add-one smoothing, and every row sums to 1")


def ch02_nll(nll, P, train, val, stoi):
    for name, ws in (("train", train), ("val", val)):
        ref = _bigram_nll(P, ws, stoi)
        got = float(nll(P, ws))
        if not _close(got, ref, 1e-4):
            _fail(f"{name} NLL should be {ref:.4f}, got {got:.4f}")
    _ok(f"train NLL {_bigram_nll(P, train, stoi):.4f}, val NLL {_bigram_nll(P, val, stoi):.4f}")


def ch02_forward_loss(forward_loss):
    g = torch.Generator().manual_seed(0)
    W = torch.randn((27, 27), generator=g)
    xs = torch.randint(0, 27, (100,), generator=g)
    ys = torch.randint(0, 27, (100,), generator=g)
    ref = F.cross_entropy(W[xs], ys).item()
    got = float(forward_loss(W, xs, ys))
    if not _close(got, ref, 1e-4):
        _fail(f"expected loss {ref:.5f}, got {got:.5f}")
    _ok("your softmax + NLL matches F.cross_entropy")


def ch02_trained(W, P, xs_val, ys_val):
    nn_val = F.cross_entropy(W.detach()[xs_val], ys_val).item()
    count_val = -torch.log(P[xs_val, ys_val]).mean().item()
    if nn_val > count_val + 0.03:
        _fail(f"val loss {nn_val:.4f}, counting model gets {count_val:.4f}. Train more / higher lr.")
    _ok(f"neural val loss {nn_val:.4f} vs counting {count_val:.4f}. Same model, learned instead of counted.")


# =============================================================================
# 03 · MLP
# =============================================================================
_MLP_SHAPES = {"C": (27, 10), "W1": (30, 200), "b1": (200,), "W2": (200, 27), "b2": (27,)}


def ch03_params(params):
    for k, shape in _MLP_SHAPES.items():
        if k not in params:
            _fail(f"missing params['{k}']")
        if tuple(params[k].shape) != shape:
            _fail(f"params['{k}'] should be {shape}, got {tuple(params[k].shape)}")
        if not params[k].requires_grad:
            _fail(f"params['{k}'].requires_grad should be True")
    n = sum(p.numel() for p in params.values())
    _ok(f"{n} parameters")


def ch03_forward(forward, params):
    g = torch.Generator().manual_seed(0)
    X = torch.randint(0, 27, (5, 3), generator=g)
    p = params
    with torch.no_grad():
        ref = torch.tanh(p["C"][X].view(5, -1) @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]
        got = forward(params, X)
    if tuple(got.shape) != (5, 27):
        _fail(f"logits should be (batch, 27) = (5, 27), got {tuple(got.shape)}")
    if not torch.allclose(got, ref, atol=1e-5):
        _fail("shape is right but values differ. Check the view/concat and the tanh.")
    _ok("forward pass correct")


def ch03_init(init_params_fixed, forward, X, Y):
    p = init_params_fixed()
    with torch.no_grad():
        loss = F.cross_entropy(forward(p, X[:5000]), Y[:5000]).item()
        h = torch.tanh(p["C"][X[:5000]].view(5000, -1) @ p["W1"] + p["b1"])
    sat = (h.abs() > 0.97).float().mean().item()
    if loss > 3.4:
        _fail(f"initial loss {loss:.3f}, should be close to -ln(1/27) = 3.296")
    if sat > 0.3:
        _fail(f"loss is fine, but {sat:.0%} of hidden units are saturated (|tanh| > 0.97). Scale W1 down too.")
    _ok(f"initial loss {loss:.3f} (ideal 3.296), {sat:.1%} of tanh units saturated")


def ch03_step(train_step, init, forward, X, Y, lr=0.1):
    X, Y = X[:32], Y[:32]
    mine, ref = init(), init()
    for k in range(2):
        loss = F.cross_entropy(forward(ref, X), Y)
        grads = torch.autograd.grad(loss, list(ref.values()))
        with torch.no_grad():
            for p, d in zip(ref.values(), grads):
                p -= lr * d
        got = train_step(mine, X, Y, lr)
        if not isinstance(got, float):
            _fail(f"train_step should return the loss as a plain number, got {type(got).__name__}")
        if not _close(got, loss.item(), 1e-4):
            _fail(f"step {k + 1}: the loss before the update should be {loss.item():.4f}, got {got:.4f}")
        if not all(torch.allclose(mine[name], ref[name], atol=1e-5) for name in ref):
            _fail("the parameters are wrong after one step. Check the direction and size of the update." if k == 0 else
                  "the first step is right but the second is wrong. Are gradients from the first step still there?")
    _ok("one training step: loss, gradients and update are right")


def ch03_trained(forward, params, X, Y, target=2.20):
    with torch.no_grad():
        loss = F.cross_entropy(forward(params, X), Y).item()
    if loss > target:
        _fail(f"val loss {loss:.4f}, target ≤ {target}")
    _ok(f"val loss {loss:.4f} (bigram was ~2.45)")


# =============================================================================
# 04 · diagnostics
# =============================================================================
def _propagate(scale, n_layers=10, fan=100, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((1000, fan), generator=g)
    stds = []
    for _ in range(n_layers):
        W = torch.randn((fan, fan), generator=g) * scale
        x = torch.tanh(x @ W)
        stds.append(x.std().item())
    return stds


def ch04_propagate(propagate):
    for scale in (1.0, 0.1, (5 / 3) / 10, 0.01):
        ref = _propagate(scale)
        got = [float(s) for s in propagate(scale)]
        if len(got) != 10:
            _fail(f"expected 10 stds (one per layer), got {len(got)}")
        if not all(_close(a, b, 1e-4) for a, b in zip(got, ref)):
            _fail(f"scale={scale}: expected {[round(r, 3) for r in ref]}, got {[round(r, 3) for r in got]}")
    _ok("propagate matches")


def ch04_batchnorm(BatchNorm1d):
    torch.manual_seed(0)
    mine = BatchNorm1d(10)
    ref = torch.nn.BatchNorm1d(10, eps=1e-5, momentum=0.1)
    for step in range(3):
        x = torch.randn(32, 10) * 3 + 2
        with torch.no_grad():
            a, b = mine(x), ref(x)
        if not torch.allclose(a, b, atol=1e-5):
            _fail(f"training-mode output differs from nn.BatchNorm1d at call {step}")
    if not torch.allclose(mine.running_mean.view(-1), ref.running_mean, atol=1e-5):
        _fail("running_mean differs. Update rule: (1 - momentum) * old + momentum * batch_mean")
    if not torch.allclose(mine.running_var.view(-1), ref.running_var, atol=1e-5):
        _fail("running_var differs. PyTorch updates it with the UNBIASED batch variance (x.var(0)).")
    mine.training = False
    ref.eval()
    x = torch.randn(5, 10)
    with torch.no_grad():
        if not torch.allclose(mine(x), ref(x), atol=1e-5):
            _fail("eval-mode output differs. In eval, normalize with running_mean / running_var.")
    _ok("BatchNorm1d matches torch.nn.BatchNorm1d in train and eval mode")


def ch04_act_stats(act_stats):
    torch.manual_seed(0)
    t = torch.tanh(torch.randn(10000) * 2)
    m, s, sat = (float(v) for v in act_stats(t))
    if not (_close(m, t.mean().item(), 1e-5) and _close(s, t.std().item(), 1e-5)):
        _fail("mean/std wrong")
    if not _close(sat, (t.abs() > 0.97).float().mean().item(), 1e-5):
        _fail("saturated fraction should be the fraction of entries with |t| > 0.97 (a number in [0, 1])")
    _ok("act_stats correct")


def ch04_update_ratio(update_ratio):
    torch.manual_seed(0)
    p = torch.randn(50, 50)
    p.grad = torch.randn(50, 50) * 0.01
    ref = math.log10((0.1 * p.grad).std().item() / p.data.std().item())
    got = float(update_ratio(p, 0.1))
    if not _close(got, ref, 1e-4):
        _fail(f"expected {ref:.4f}, got {got:.4f}")
    _ok(f"update_ratio correct ({got:.2f} here means each step changes weights by ~{10**got:.0e} of their size)")


# =============================================================================
# 05 · backprop ninja
# =============================================================================
def ch05_grads(names, ns, tol=1e-6):
    """ns = the notebook's globals(). For each name, compares ns['d' + name] with ns[name].grad."""
    bad = []
    for name in names:
        t = ns[name]
        mine = ns.get("d" + name)
        if mine is None or not isinstance(mine, torch.Tensor):
            print(f"   {name:15s} | d{name} not defined yet")
            bad.append(name)
            continue
        if tuple(mine.shape) != tuple(t.grad.shape):
            print(f"❌ {name:15s} | shape {tuple(mine.shape)}, should be {tuple(t.grad.shape)}")
            bad.append(name)
            continue
        diff = (mine - t.grad).abs().max().item()
        mark = "✅" if diff < tol else "❌"
        print(f"{mark} {name:15s} | max diff {diff:.1e}")
        if diff >= tol:
            bad.append(name)
    if bad:
        _fail(f"fix: {', '.join(bad)}. Start with the FIRST wrong one; later ones inherit its error.")
    _ok("all match autograd")


def ch05_fused_ce(dlogits, logits, Yb):
    lt = logits.detach().clone().requires_grad_()
    F.cross_entropy(lt, Yb).backward()
    diff = (dlogits - lt.grad).abs().max().item()
    if diff > 1e-6:
        _fail(f"max diff {diff:.1e}")
    _ok(f"fused cross-entropy backward matches (max diff {diff:.1e})")


def ch05_fused_bn(dhprebn, hprebn):
    diff = (dhprebn - hprebn.grad).abs().max().item()
    if diff > 1e-6:
        _fail(f"max diff {diff:.1e}")
    _ok(f"fused batchnorm backward matches (max diff {diff:.1e})")
