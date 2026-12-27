"""CPU reference implementations for Stage 6, with deliberately visible accounting."""

import copy
from collections import deque
from dataclasses import dataclass

import torch
from torch import nn

from . import runs


def quantise(w, bits=4, group=32):
    """Symmetric nearest rounding with one scale per contiguous row group."""
    if bits not in (4, 8) or w.ndim != 2 or group <= 0 or w.shape[1] % group:
        raise ValueError("Use 4 or 8 bits and a group size dividing the input width.")
    limit = 2 ** (bits - 1) - 1
    grouped = w.float().reshape(w.shape[0], -1, group)
    peak = grouped.abs().amax(-1, keepdim=True)
    scale = torch.where(peak == 0, 1.0, peak / limit)
    codes = (grouped / scale).round().clamp(-limit, limit).to(torch.int8)
    return codes, scale


def pack(codes):
    """Offset binary, two signed 4-bit entries per byte, low half first."""
    if codes.shape[-1] % 2 or codes.min() < -8 or codes.max() > 7:
        raise ValueError("Supply pairs of signed four-bit values.")
    u = (codes.to(torch.int16) + 8).to(torch.uint8)
    return u[..., ::2] | (u[..., 1::2] << 4)


def unpack(data):
    halves = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    return halves.to(torch.int8) - 8


@torch.no_grad()
def simulate(model, bits=4, group=32):
    """Return a float model with rounded dense weights and the actual compressed byte count.

    The arrays are packed, counted, then decoded immediately. There is no inference speedup.
    """
    test = copy.deepcopy(model).eval()
    original = sum(p.nbytes for p in model.parameters())
    nbytes = original
    err = power = 0.0
    for layer in test.modules():
        if isinstance(layer, nn.Linear):
            w = layer.weight
            padded = torch.nn.functional.pad(w, (0, (-w.size(1)) % group))
            codes, scale = quantise(padded, bits, group)
            stored = pack(codes) if bits == 4 else codes
            nbytes += stored.nbytes + scale.nbytes - w.nbytes
            recovered = unpack(stored) if bits == 4 else stored
            estimate = (recovered * scale).reshape_as(padded)[:, : w.size(1)]
            err += (w - estimate).square().sum().item()
            power += w.square().sum().item()
            w.copy_(estimate)
    return test, {
        "bytes": nbytes,
        "original": original,
        "relative_rmse": (err / power) ** 0.5,
    }


@torch.no_grad()
def on_text(model, text):
    tokens = runs.encode(text)
    return runs.token_loss(model(tokens[:, :-1]), tokens[:, 1:]).item()


@dataclass
class Job:
    name: str
    arrival: int
    length: int


def serve(jobs, slots, continuous=True):
    """One unit-cost tick produces one output token for each active request.

    This decode-only model has no prefill work or memory bottleneck.
    """
    if slots < 1 or not jobs or any(j.arrival < 0 or j.length <= 0 for j in jobs):
        raise ValueError(
            "Need nonempty requests with positive lengths and positive slots."
        )
    if len({j.name for j in jobs}) != len(jobs):
        raise ValueError("Use distinct request names.")
    waiting = deque(sorted(jobs, key=lambda j: j.arrival))
    started, done = {}, {}
    active = []
    t = 0
    trace = []
    while waiting or active:
        if continuous or not active:
            while waiting and waiting[0].arrival <= t and len(active) < slots:
                j = waiting.popleft()
                active.append(j)
                started[j.name] = t
        trace.append([j.name for j in active])
        t += 1
        for j in active:
            if t == started[j.name] + j.length:
                done[j.name] = t
        active = [j for j in active if j.name not in done]
    return trace, {
        j.name: (started[j.name] + 1 - j.arrival, done[j.name] - j.arrival)
        for j in jobs
    }


class Pages:
    """A physical page identifier can be reused after the original request exits."""

    def __init__(self, total, page_size):
        if min(total, page_size) <= 0:
            raise ValueError("Positive page count and size required.")
        self.size = page_size
        self.free = list(range(total - 1, -1, -1))
        self.tables = {}
        self.length = {}

    def append(self, name, count=1):
        if count <= 0:
            raise ValueError("The appended count must be positive.")
        new_length = self.length.get(name, 0) + count
        need = (new_length + self.size - 1) // self.size - len(
            self.tables.get(name, [])
        )
        if need > len(self.free):
            raise MemoryError("Defer this request. No extra page available.")
        table = self.tables.setdefault(name, [])
        table.extend(self.free.pop() for _ in range(need))
        self.length[name] = new_length

    def locate(self, name, index):
        if index < 0 or index >= self.length[name]:
            raise IndexError("This position has no stored key.")
        page, offset = divmod(index, self.size)
        return self.tables[name][page], offset

    def finish(self, name):
        self.free.extend(reversed(self.tables.pop(name)))
        del self.length[name]


def accept_prob(p, q):
    """For entries with q=0 the event cannot be proposed. Use zero by convention."""
    out = torch.zeros_like(p)
    possible = q > 0
    out[possible] = (p[possible] / q[possible]).clamp_max(1)
    return out


def residual(p, q):
    weights = (p - q).clamp_min(0)
    mass = weights.sum()
    if mass <= 0:
        raise ValueError("Identical laws cannot reject a proposal.")
    return weights / mass


def verify(proposal, p, q, rng):
    """p contains one extra row for a bonus draw after full acceptance."""
    if len(p) != len(q) + 1 or len(q) != len(proposal):
        raise ValueError(
            "One draft and target row per proposal plus one target bonus row."
        )
    result = []
    for j, x in enumerate(proposal):
        if q[j, x] <= 0:
            raise ValueError("Draft token has zero probability under its proposal.")
        if torch.rand((), generator=rng) < accept_prob(p[j], q[j])[x]:
            result.append(int(x))
        else:
            r = residual(p[j], q[j])
            result.append(int(torch.multinomial(r, 1, generator=rng)))
            return result, j
    result.append(int(torch.multinomial(p[-1], 1, generator=rng)))
    return result, len(proposal)


@torch.no_grad()
def draft_block(model, prefix, transition, count, seed=21):
    """Demonstrate one exact speculative block with a bigram proposal, batch size one."""
    if prefix.ndim != 2 or prefix.shape[0] != 1 or count < 1:
        raise ValueError("One prompt and at least one proposed token are required.")
    rng = torch.Generator().manual_seed(seed)
    proposal, dist = [], []
    previous = int(prefix[0, -1])
    for _ in range(count):
        q = transition[previous]
        previous = int(torch.multinomial(q, 1, generator=rng))
        dist.append(q)
        proposal.append(previous)
    combined = torch.cat((prefix, torch.tensor([proposal])), dim=1)
    p = model(combined)[0, prefix.shape[1] - 1 :].softmax(-1)
    q = torch.stack(dist)
    emitted, n = verify(proposal, p, q, rng)
    return proposal, emitted, n


@torch.no_grad()
def study(path):
    """Produce traces for the recorded Stage 6 quantisation and speculative experiments."""
    from .boxoffice import write

    path.mkdir(parents=True, exist_ok=False)
    train, val = runs.corpus()
    x, y = runs.batch(val, torch.Generator().manual_seed(405), 256)
    model = runs.reference()
    logits = model(x)
    rows = []
    for bits in (8, 4):
        for size in (8, 16, 32):
            approx, stats = simulate(model, bits, size)
            out = approx(x)
            changed = (logits.argmax(-1) != out.argmax(-1)).float().mean().item()
            rows.append(
                {
                    "bits": bits,
                    "group": size,
                    **stats,
                    "val": runs.token_loss(out, y).item(),
                    "changed": changed,
                }
            )
    write(rows, path / "quant.csv")
    v = model.cfg.vocab
    counts = torch.bincount(train[:-1] * v + train[1:], minlength=v * v).reshape(v, v)
    trans = (counts.float() + 1) / (counts.sum(1, keepdim=True) + v)
    from .practice import save_weights

    save_weights(nn.Embedding.from_pretrained(trans), path / "bigram.npz")
    trials = []
    for length in (1, 2, 4, 8):
        for i, ids in enumerate(x):
            _, out, n = draft_block(model, ids[None, :16], trans, length, seed=i + 77)
            trials.append(
                {"draft": length, "row": i, "accepted": n, "written": len(out)}
            )
    write(trials, path / "draft.csv")


def bigram():
    from .practice import load_weights

    n = len(runs.ALPHABET)
    return load_weights(nn.Embedding(n, n), runs.TRACES / "bigram.npz").weight.detach()


if __name__ == "__main__":
    from .practice import ROOT

    torch.set_num_threads(1)
    study(ROOT / "out" / "inference")
