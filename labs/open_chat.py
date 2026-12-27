"""Optional Stage 5 extension for a local Qwen2-family causal language model.

Run from the repository root. The built-in ticket examples are original.
The CUDA path keeps float32 weights and uses bfloat16 autocast.
"""

import argparse
import json
import re
from importlib import import_module
from pathlib import Path

import torch
from torch import nn

from . import boxoffice as lab
from .large import ending_sums


def request(a, b, *, last=False):
    instruction = (
        "Give the last digit only."
        if last
        else "Reply with the count followed by tickets."
    )
    return (
        f"Guest: {a} adults and {b} children. How many tickets? {instruction}\nClerk:"
    )


def encode(tok, s):
    return tok.encode(s, add_special_tokens=False)


def examples(tok, pairs, device):
    """Encode completion separately to make the token boundary explicit."""
    prefixes = [encode(tok, request(a, b)) for a, b in pairs]
    rows = []
    for direct in (True, False):
        for (a, b), ids in zip(pairs, prefixes, strict=True):
            answer = f" {a + b} tickets" if direct else f" total {a + b}"
            rows.append(ids + encode(tok, answer) + [tok.eos_token_id])
    starts = torch.tensor([len(x) for x in prefixes] * 2, device=device)
    ends = torch.tensor([len(x) for x in rows], device=device)
    tokens = nn.utils.rnn.pad_sequence(
        [torch.tensor(x) for x in rows],
        batch_first=True,
        padding_value=tok.eos_token_id,
    ).to(device)
    return tokens, starts, ends


def output(model, ids):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=ids.is_cuda):
        return model(input_ids=ids, use_cache=False).logits.float()


def scores(model, tok, pairs, device, *, direct_only=False):
    tokens, starts, ends = examples(tok, pairs, device)
    if direct_only:
        n = len(pairs)
        tokens, starts, ends = tokens[:n], starts[:n], ends[:n]
    logits = output(model, tokens)
    return ending_sums(logits, tokens, starts, ends), ends - starts


def digit_scores(model, tok, pairs, device):
    digits = [encode(tok, str(i)) for i in range(10)]
    if any(len(t) != 1 for t in digits) or len({t[0] for t in digits}) != 10:
        raise ValueError(
            "The digit experiment requires ten distinct, single-token digits."
        )
    vocab_ids = torch.tensor([t[0] for t in digits], device=device)
    rows = [torch.tensor(encode(tok, request(a, b, last=True))) for a, b in pairs]
    tokens = nn.utils.rnn.pad_sequence(
        rows, batch_first=True, padding_value=tok.eos_token_id
    ).to(device)
    last = torch.tensor([len(r) - 1 for r in rows], device=device)
    logits = output(model, tokens)[torch.arange(len(rows), device=device), last]
    return logits.index_select(1, vocab_ids).log_softmax(-1)


def install(model, rank):
    targets = [
        (m, name, layer)
        for m in model.modules()
        for name, layer in m.named_children()
        if name in ("q_proj", "v_proj") and isinstance(layer, nn.Linear)
    ]
    if not targets:
        raise ValueError("No linear q_proj or v_proj targets found.")
    model.requires_grad_(False)
    for parent, name, layer in targets:
        setattr(parent, name, lab.LowRank(layer, rank, alpha=rank * 2))
    return targets


def replies(model, tok, pairs, device, limit=12):
    """Align all prompt ends on the right. A missing stop token is a failed reply."""
    eos = tok.eos_token_id
    prompts = [torch.tensor(encode(tok, request(a, b))) for a, b in pairs]
    batch = nn.utils.rnn.pad_sequence(
        prompts, batch_first=True, padding_value=eos, padding_side="left"
    ).to(device)
    # Keep the same numerical precision as the test with supplied answers.
    with torch.autocast(batch.device.type, dtype=torch.bfloat16, enabled=batch.is_cuda):
        ids = model.generate(
            input_ids=batch,
            attention_mask=batch.ne(eos).long(),
            max_new_tokens=limit,
            do_sample=False,
            num_beams=1,
            eos_token_id=eos,
            pad_token_id=eos,
        )
    for row in ids[:, batch.size(1) :].tolist():
        yield tok.decode(row[: row.index(eos)]).strip() if eos in row else None


@torch.no_grad()
def provided_answers(model, tok, pairs, device):
    """Compare two supplied correct answers. This never asks the model to add."""
    rows = []
    for i in range(0, len(pairs), 6):
        lp, lengths = scores(model, tok, pairs[i : i + 6], device)
        direct, other = lp.chunk(2)
        rows.append(torch.stack((direct, other, lengths.chunk(2)[0]), dim=1))
    direct, other, counts = torch.cat(rows).unbind(-1)
    return {
        "prefer": int((direct > other).sum()),
        "margin": (direct - other).mean().item(),
        "nll": (-direct.sum() / counts.sum()).item(),
        "total_tokens": int(counts.sum()),
    }


@torch.no_grad()
def evaluate(model, tok, pairs, device, phase):
    model.eval()
    if phase == "group":
        logits = digit_scores(model, tok, pairs, device)
        target = torch.tensor([sum(p) % 10 for p in pairs], device=device)
        reward = logits.exp().gather(1, target[:, None]).mean().item()
        return {
            "greedy": (logits.argmax(1) == target).float().mean().item(),
            "reward": reward,
        }
    answers = list(replies(model, tok, pairs, device))
    exact = sum(
        answer == f"{a + b} tickets"
        for answer, (a, b) in zip(answers, pairs, strict=True)
    )
    valid = sum(
        bool(re.fullmatch("[0-9]+ tickets", answer or "")) for answer in answers
    )
    return {
        **provided_answers(model, tok, pairs, device),
        "direct_exact": exact / len(pairs),
        "formatted": valid / len(pairs),
        "stopped": sum(a is not None for a in answers) / len(pairs),
        "count": len(pairs),
    }


def train(model, tok, args):
    phase = args.phase
    if tok.eos_token_id is None:
        raise ValueError("A stop token is required.")
    device = next(model.parameters()).device
    rng = torch.Generator().manual_seed(args.seed)
    prompts = lab.cases()
    dev = lab.cases("dev")
    if args.rank:
        targets = install(model, args.rank)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    print("Trainable parameters", sum(p.numel() for p in params), flush=True)
    # Cache reference numbers before any optimisation instead of a second model.
    reference = {}
    model.eval()
    if phase != "sft":
        with torch.no_grad():
            for first in range(0, len(prompts), args.batch):
                batch = prompts[first : first + args.batch]
                if phase == "dpo":
                    direct, other = scores(model, tok, batch, device)[0].chunk(2)
                    values = torch.stack((direct, other), dim=1)
                else:
                    values = digit_scores(model, tok, batch, device)
                reference.update(zip(batch, values, strict=True))
    result = {"before": evaluate(model, tok, dev, device, phase)}
    result["trainable"] = sum(p.numel() for p in params)
    print(result, flush=True)
    # Keep dropout disabled so old and current scores refer to the same policies.
    for i in range(args.steps):
        pairs = lab.sample(prompts, args.batch, rng)
        opt.zero_grad(set_to_none=True)
        if phase == "sft":
            prob, lengths = scores(model, tok, pairs, device, direct_only=True)
            loss = -prob.sum() / lengths.sum()
        elif phase == "dpo":
            p = scores(model, tok, pairs, device)[0].chunk(2)
            ref = torch.stack([reference[k] for k in pairs])
            loss = lab.dpo_loss(*p, ref[:, 0], ref[:, 1])
        else:
            with torch.no_grad():
                old = digit_scores(model, tok, pairs, device)
                selected = torch.multinomial(
                    old.exp().cpu(), 8, replacement=True, generator=rng
                ).to(device)
                y = torch.tensor([sum(k) % 10 for k in pairs], device=device)
                adv = lab.advantages((selected == y[:, None]).float())
                ref = torch.stack([reference[k] for k in pairs])
            current = digit_scores(model, tok, pairs, device)
            gain = lab.clipped(
                current.gather(1, selected), old.gather(1, selected), adv
            )
            loss = -gain.mean() + 0.05 * lab.exact_kl(current, ref).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if (i + 1) % 10 == 0 or i + 1 == args.steps:
            print(i + 1, loss.item(), flush=True)
    if args.rank:
        for parent, name, _ in targets:
            setattr(parent, name, getattr(parent, name).merged())
    result["after"] = evaluate(model, tok, dev, device, phase)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--phase", choices=["sft", "dpo", "group"], default="sft")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Skip the merged checkpoint when comparing settings.",
    )
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    if args.rank < 0 or args.steps < 1 or args.batch < 1 or args.lr <= 0:
        raise ValueError("Use positive training settings and nonnegative adapter rank.")
    if args.device == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("The CUDA experiment requires bfloat16 support.")
    if args.out.exists():
        raise FileExistsError("Choose a new output directory.")
    transformers = import_module("transformers")
    torch.manual_seed(args.seed)
    tok = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True, dtype=torch.float32
    ).to(args.device)
    metrics = train(model, tok, args)
    print(metrics)
    args.out.mkdir(parents=True, exist_ok=False)
    if not args.metrics_only:
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
    (args.out / "experiment.json").write_text(
        json.dumps({"run": vars(args), "metrics": metrics}, indent=2, default=str)
    )


if __name__ == "__main__":
    main()
