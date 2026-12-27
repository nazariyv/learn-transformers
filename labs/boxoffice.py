"""An offline post-training laboratory with known answers and fixed data splits.

One word or number is one token. The preference task changes response style.
The reward task uses a separate constrained one-number policy.
"""

import argparse
import copy
import csv
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from . import decoder as lm
from .large import ending_sums
from .practice import ROOT, load_weights, save_weights, seeded

MAX = 16
VOCAB = [str(j) for j in range(2 * MAX + 1)] + [
    "adults",
    "children",
    "tickets",
    "total",
    "record",
    "guest",
    "clerk",
    "?",
    "<end>",
]
ID = {s: i for i, s in enumerate(VOCAB)}
CFG = lm.Config(len(VOCAB), width=48, layers=2, heads=4, kv_heads=2, context=16)
STORE = ROOT / "labs" / "results"


class NumberEmbedding(nn.Module):
    """Treat a count n as a point on one learned line. Other words keep a table."""

    def __init__(self):
        super().__init__()
        self.names = nn.Embedding(len(VOCAB), CFG.width)
        nn.init.normal_(self.names.weight, std=0.5 / math.sqrt(CFG.width))
        self.proj = nn.Linear(2, CFG.width, bias=False)
        nn.init.normal_(self.proj.weight, std=0.07)

    def forward(self, ids):
        x = ids.float() / MAX
        number = self.proj(torch.stack((torch.ones_like(x), x), dim=-1))
        return torch.where((ids <= 2 * MAX).unsqueeze(-1), number, self.names(ids))


def new_model(ordered=True):
    with seeded(16):
        model = lm.Decoder(CFG)
        if ordered:
            model.embed = NumberEmbedding()
    return model


def cases(split="train"):
    """Reserve whole unordered pairs, then present both orders within each split."""
    keys = [(a, b) for a in range(1, MAX + 1) for b in range(a, MAX + 1)]
    random.Random(43).shuffle(keys)
    groups = {"train": keys[:100], "dev": keys[100:118], "test": keys[118:]}
    return [
        p for a, b in groups[split] for p in ([(a, b)] if a == b else [(a, b), (b, a)])
    ]


def encode(s):
    return [ID[token] for token in s.split()]


def text(row):
    return " ".join(VOCAB[int(i)] for i in row)


def prompt(a, b):
    return f"guest {a} adults {b} children ? clerk"


def reply(a, b, style="direct"):
    if style == "direct":
        return f"{a + b} tickets <end>"
    if style == "total":
        return f"total {a + b} <end>"
    raise ValueError("Unknown reply style.")


def render(pair, style="direct"):
    a, b = pair
    if style == "ledger":
        return f"record {a} adults {b} children total {a + b} tickets <end>"
    return f"{prompt(a, b)} {reply(a, b, style)}"


def sample(pairs, n, rng):
    return [pairs[i] for i in torch.randint(len(pairs), (n,), generator=rng).tolist()]


def prompts(pairs):
    return torch.tensor([encode(prompt(a, b)) for a, b in pairs])


def batch(pairs, style="direct", rng=None):
    if style == "mix":
        choices = torch.randint(2, (len(pairs),), generator=rng).tolist()
        styles = ["total" if k else "direct" for k in choices]
    else:
        styles = [style] * len(pairs)
    return torch.tensor(
        [encode(render(p, s)) for p, s in zip(pairs, styles, strict=True)]
    )


def completion_loss(logits, tokens, starts, ends):
    lp = ending_sums(logits, tokens, starts, ends)
    return -lp.sum() / (ends - starts).sum()


def split_answer(answer):
    words = answer.split()
    if len(words) != 3 or words[-1] != "<end>":
        return None, None
    if words[0] in ID and words[0].isdigit() and words[1] == "tickets":
        return int(words[0]), "direct"
    if words[0] == "total" and words[1] in ID and words[1].isdigit():
        return int(words[1]), "total"
    return None, None


@torch.no_grad()
def report(model, split="dev"):
    """Greedy free-running completions. Invalid responses stay in every denominator."""
    model.eval()
    pairs = cases(split)
    generated = lm.generate(model, prompts(pairs), 3)
    result = []
    for (a, b), row in zip(pairs, generated, strict=True):
        answer = text(row)
        value, kind = split_answer(answer)
        result.append(
            {
                "a": a,
                "b": b,
                "reply": answer,
                "ok": value == a + b,
                "valid": kind is not None,
                "direct": kind == "direct",
                "exact": answer == reply(a, b),
            }
        )
    return result


def rates(rows):
    return {
        k: sum(r[k] for r in rows) / len(rows)
        for k in ("valid", "ok", "direct", "exact")
    }


def initial(which="base"):
    if which not in ("base", "sft", "mixed"):
        raise ValueError("Choose base, sft or mixed.")
    model = new_model()
    return load_weights(model, STORE / f"tickets_{which}.npz").eval()


def supervised(
    model,
    steps,
    *,
    style="direct",
    lr=0.002,
    seed=21,
    whole=False,
    loss_fn=completion_loss,
    every=20,
):
    """Optimise the reply only unless 'whole' is true or these are ledger records."""
    pairs = cases()
    rng = torch.Generator().manual_seed(seed)
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    trace = []
    for i in range(steps):
        model.train()
        tokens = batch(sample(pairs, 32, rng), style, rng)
        end = torch.full((len(tokens),), tokens.size(1))
        start = torch.full_like(end, 1 if whole or style == "ledger" else 7)
        loss = loss_fn(model(tokens), tokens, start, end)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        if (i + 1) % every == 0 or i + 1 == steps:
            trace.append(
                {
                    "step": i + 1,
                    "loss": loss.item(),
                    "train_ok": rates(report(model, "train"))["ok"],
                    **rates(report(model)),
                }
            )
    return trace


class LowRank(nn.Module):
    """A frozen linear map plus a trainable low-rank update."""

    def __init__(self, layer, rank=4, alpha=8):
        super().__init__()
        self.base = layer.requires_grad_(False)
        w = layer.weight
        self.A = nn.Parameter(w.new_empty(rank, layer.in_features))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(w.new_zeros(layer.out_features, rank))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.A), self.B)

    @torch.no_grad()
    def merged(self):
        fused = copy.deepcopy(self.base)
        fused.weight.add_(self.scale * (self.B @ self.A))
        return fused


def adapt(model, rank=4, alpha=8):
    """Only Q and V projections get adapters. Return a new independent decoder."""
    net = copy.deepcopy(model).requires_grad_(False)
    for layer in net.blocks:
        layer.attn.q = LowRank(layer.attn.q, rank, alpha)
        layer.attn.v = LowRank(layer.attn.v, rank, alpha)
    return net


def merge(model):
    net = copy.deepcopy(model)
    for layer in net.blocks:
        layer.attn.q = layer.attn.q.merged()
        layer.attn.v = layer.attn.v.merged()
    return net.eval()


def preferred(model, pairs):
    n = len(pairs)
    tokens = torch.cat((batch(pairs), batch(pairs, "total")))
    starts = torch.full((2 * n,), 7)
    return ending_sums(model(tokens), tokens, starts, starts + 3).chunk(2)


def dpo_loss(win, lose, ref_win, ref_lose, beta=0.2):
    margin = (win - lose) - (ref_win - ref_lose).detach()
    return -F.logsigmoid(beta * margin).mean()


def preferences(model, steps=15, seed=22, beta=0.2, loss_fn=dpo_loss):
    reference = copy.deepcopy(model).requires_grad_(False).eval()
    optim = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0)
    pairs = cases()
    rng = torch.Generator().manual_seed(seed)
    trace = []
    for i in range(steps + 1):
        if i:
            examples = sample(pairs, 24, rng)
            loss = loss_fn(
                *preferred(model, examples), *preferred(reference, examples), beta
            )
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
        with torch.no_grad():
            dev = cases("dev")
            a, b = preferred(model, dev)
            c, d = preferred(reference, dev)
            trace.append(
                {
                    "step": i,
                    "margin": ((a - b) - (c - d)).mean().item(),
                    "log_chosen": a.mean().item(),
                    "log_rejected": b.mean().item(),
                    **rates(report(model)),
                }
            )
    return trace


def choices(model, ids):
    """One action per response. Restrict the first response to an integer from 0 to 32."""
    logits = model(ids)[:, -1, : 2 * MAX + 1]
    return logits.log_softmax(-1)


def advantages(rewards):
    centered = rewards - rewards.mean(-1, keepdim=True)
    return centered / rewards.std(-1, keepdim=True, correction=0).clamp_min(1e-6)


def clipped(now, old, adv, eps=0.2):
    ratio = (now - old.detach()).exp()
    bounded = ratio.clamp(1 - eps, 1 + eps)
    return torch.minimum(ratio * adv.detach(), bounded * adv.detach())


def exact_kl(logp, logref):
    return (logp.exp() * (logp - logref.detach())).sum(-1)


@torch.no_grad()
def policy_score(model, pairs):
    logp = choices(model, prompts(pairs))
    target = torch.tensor([sum(p) for p in pairs])
    prob = logp.gather(1, target[:, None]).exp().mean()
    greedy = (logp.argmax(1) == target).float().mean()
    return {"reward": prob.item(), "greedy": greedy.item()}


def reinforce(
    model,
    steps=50,
    *,
    group=8,
    seed=21,
    updates=2,
    penalty=0.05,
    advantage_fn=advantages,
    objective=clipped,
    kl_fn=exact_kl,
):
    """Finite-action GRPO-style lab. Multiple updates per frozen rollout batch."""
    if min(group, steps, updates) < 1:
        raise ValueError("Positive group, step and update counts are required.")
    reference = copy.deepcopy(model).requires_grad_(False).eval()
    optim = torch.optim.AdamW(model.parameters(), lr=0.00025, weight_decay=0.0)
    rng = torch.Generator().manual_seed(seed)
    train, dev = cases(), cases("dev")
    trace = []

    def record(step, active):
        a, b = policy_score(model, train), policy_score(model, dev)
        trace.append(
            {
                "step": step,
                "train": a["reward"],
                "dev": b["reward"],
                "greedy": b["greedy"],
                "active": active,
            }
        )

    record(0, 0.0)
    for i in range(steps):
        pairs = sample(train, 32, rng)
        ids = prompts(pairs)
        target = torch.tensor([sum(p) for p in pairs])
        with torch.no_grad():
            old = choices(model, ids)
            selected = torch.multinomial(
                old.exp(), group, replacement=True, generator=rng
            )
            rewards = (selected == target[:, None]).float()
            adv = advantage_fn(rewards)
            old_lp = old.gather(1, selected)
            ref = choices(reference, ids)
        for _ in range(updates):
            current = choices(model, ids)
            gain = objective(current.gather(1, selected), old_lp, adv)
            loss = -gain.mean() + penalty * kl_fn(current, ref).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
        active = (rewards.amax(1) != rewards.amin(1)).float().mean().item()
        if (i + 1) % 5 == 0 or i + 1 == steps:
            record(i + 1, active)
    return trace


def write(rows, path):
    with Path(path).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def experiment(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    table = new_model(False)
    supervised(table, 600, style="ledger", lr=0.003, every=100)
    supervised(table, 120, every=10)
    write(
        [{"split": s, **rates(report(table, s))} for s in ("train", "dev")],
        out / "lookup.csv",
    )
    base = new_model()
    print("Sizes", [len(cases(s)) for s in ("train", "dev", "test")])
    base_trace = supervised(base, 600, style="ledger", lr=0.003, every=100)
    print("Ledger", base_trace[-1])
    save_weights(base, out / "tickets_base.npz")
    write(base_trace, out / "ledger.csv")
    history = []
    for kind in ("whole", "direct", "mix", "lora"):
        with seeded(14):
            model = adapt(base) if kind == "lora" else copy.deepcopy(base)
        log = supervised(
            model,
            120,
            style="mix" if kind == "mix" else "direct",
            lr=0.006 if kind == "lora" else 0.002,
            whole=kind == "whole",
            every=10,
        )
        if kind in ("direct", "mix"):
            name = "sft" if kind == "direct" else "mixed"
            save_weights(model, out / f"tickets_{name}.npz")
        history.extend({"type": kind, **row} for row in log)
        print(kind, log[-1], "training", rates(report(model, "train")))
    write(history, out / "sft.csv")
    mixed = load_weights(new_model(), out / "tickets_mixed.npz")
    pref = preferences(mixed)
    write(pref, out / "dpo.csv")
    print("Preference", pref[0], pref[-1])
    logs = []
    for seed in (21, 47, 61):
        model = load_weights(new_model(), out / "tickets_sft.npz")
        trace = reinforce(model, seed=seed)
        print("Policy", seed, trace[0], trace[-1])
        logs.extend({"seed": seed, **row} for row in trace)
    write(logs, out / "policy.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "out" / "tickets")
    args = p.parse_args()
    torch.set_num_threads(1)
    experiment(args.out)
