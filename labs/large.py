"""Optional single-device GPT-2-shaped run on local token shards.

Nothing is downloaded. See stage3l/README.md for data, memory and comparison rules.
Run with python -m labs.large --help. No model is created on import.
"""

import argparse
import json
import math
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .decoder import Config, Decoder
from .practice import ROOT

GPT2 = Config(
    vocab=50257,
    width=768,
    heads=12,
    kv_heads=12,
    layers=12,
    context=1024,
    rotary=False,
    gated=False,
    bias=True,
    rms=False,
    qk_norm=False,
)
SMALL = Config(
    vocab=257,
    width=32,
    heads=2,
    kv_heads=2,
    layers=2,
    context=32,
    rotary=False,
    gated=False,
    bias=True,
    rms=False,
    qk_norm=False,
)


class GPT(Decoder):
    """Learned positions, pre-LN, tied readout and scaled residual projections."""

    def __init__(self, cfg=GPT2):
        super().__init__(cfg)
        self.readout.weight = self.embed.weight
        for block in self.blocks:
            for proj in (block.attn.out, block.ff.down):
                nn.init.normal_(proj.weight, std=0.02 / math.sqrt(2 * cfg.layers))

    def init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)


def pack_jsonl(source, folder, size=10_000_000):
    """One local UTF-8 JSON object with 'text' per line. Add an EOT between documents."""
    import tiktoken

    if size < 1:
        raise ValueError("Shard size must be positive.")
    enc = tiktoken.get_encoding("gpt2")
    folder = Path(folder)
    folder.mkdir(exist_ok=False, parents=True)
    data = np.empty(size, dtype=np.uint16)
    filled = part = 0
    with Path(source).open(encoding="utf-8") as f:
        for line in f:
            tokens = [enc.eot_token, *enc.encode_ordinary(json.loads(line)["text"])]
            start = 0
            while start < len(tokens):
                take = min(len(tokens) - start, size - filled)
                data[filled : filled + take] = tokens[start : start + take]
                filled += take
                start += take
                if filled == size:
                    np.save(folder / f"{part:06}.npy", data, allow_pickle=False)
                    filled = 0
                    part += 1
    if filled:
        np.save(folder / f"{part:06}.npy", data[:filled], allow_pickle=False)


def shards(folder, vocab):
    """Read-only memory maps. Reject out-of-range, non-integer, or empty shards."""
    files = sorted(Path(folder).glob("*.npy"))
    if not files:
        raise ValueError(f"No one-dimensional .npy token shards in {folder}.")
    arrays = [np.load(f, mmap_mode="r", allow_pickle=False) for f in files]
    for name, arr in zip(files, arrays, strict=True):
        if (
            arr.ndim != 1
            or arr.size == 0
            or arr.dtype.kind not in "iu"
            or arr.min() < 0
            or arr.max() >= vocab
        ):
            raise ValueError(f"Invalid token shard {name}")
    return arrays


def sequence(arrays, b, t, start=0) -> Iterator:
    """No wraparound. Use the last token of each window as the next input."""
    edges = np.cumsum([0] + [len(a) for a in arrays])
    n = b * t
    while start + n < edges[-1]:
        lo = start
        parts = []
        while lo < start + n + 1:
            i = int(np.searchsorted(edges, lo, side="right") - 1)
            end = min(edges[i + 1], start + n + 1)
            parts.append(arrays[i][lo - edges[i] : end - edges[i]])
            lo = end
        ids = torch.from_numpy(np.concatenate(parts).astype(np.int64, copy=False))
        yield ids[:-1].view(b, t), ids[1:].view(b, t)
        start += n


def ending_sums(logits, tokens, starts, ends):
    """Half-open intervals of completion tokens, all indices in the input sequence."""
    positions = torch.arange(1, tokens.shape[1], device=tokens.device)
    use = (positions >= starts[:, None]) & (positions < ends[:, None])
    lp = logits[:, :-1].float().log_softmax(-1)
    observed = lp.gather(-1, tokens[:, 1:, None]).squeeze(-1)
    return observed.masked_fill(~use, 0).sum(-1)


@torch.no_grad()
def hellaswag(model, source, encoder=None, limit=None):
    """Completion protocol on local labelled JSONL. Report skipped long questions."""
    if encoder is None:
        import tiktoken

        encoder = tiktoken.get_encoding("gpt2").encode_ordinary
    device = next(model.parameters()).device
    right = length_right = count = skipped = 0
    model.eval()
    with Path(source).open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            item = json.loads(line)
            prompt = encoder(item["ctx"])
            endings = [encoder(" " + s) for s in item["endings"]]
            label = int(item["label"])
            if (
                not prompt
                or len(endings) != 4
                or not all(endings)
                or not 0 <= label < 4
            ):
                raise ValueError(
                    "Expected one nonempty prompt, four endings and a label in 0..3."
                )
            starts = torch.full((4,), len(prompt), device=device)
            lengths = torch.tensor(list(map(len, endings)), device=device)
            ends = starts + lengths
            width = int(ends.max())
            if width > model.cfg.context:
                skipped += 1
                continue
            tokens = torch.zeros(4, width, dtype=torch.long, device=device)
            for j, ending in enumerate(endings):
                row = prompt + ending
                tokens[j, : len(row)] = torch.tensor(row, device=device)
            lp = ending_sums(model(tokens), tokens, starts, ends)
            right += int(lp.argmax()) == label
            length_right += int((lp / lengths).argmax()) == label
            count += 1
    if not count:
        raise ValueError("No scorable questions.")
    return {
        "scored": count,
        "skipped": skipped,
        "accuracy": right / count,
        "per_token": length_right / count,
    }


def schedule(i, total, warm):
    if i < warm:
        return (i + 1) / warm
    p = (i + 1 - warm) / (total - warm)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * p))


def run(args):
    small = args.smoke
    cfg = SMALL if small else GPT2
    b, t, k = args.batch, cfg.context, args.accumulate
    if (
        min(args.updates, b, k, args.evaluate_every, args.val_batches, args.stop_after)
        < 1
    ):
        raise ValueError("Update and batch counts must be positive.")
    if not small and (not args.train or not args.val):
        raise ValueError("Provide separate --train and --val folders, or use --smoke.")
    if small:
        rng = np.random.default_rng(91)
        train = [rng.integers(cfg.vocab, size=args.updates * b * t * k + 1)]
        val = [rng.integers(cfg.vocab, size=args.val_batches * b * t + 1)]
    else:
        if args.train.resolve() == args.val.resolve():
            raise ValueError("The train and validation folders must differ.")
        train, val = shards(args.train, cfg.vocab), shards(args.val, cfg.vocab)
    per = b * t * k
    if (
        sum(map(len, train)) < args.updates * per + 1
        or sum(map(len, val)) < args.val_batches * b * t + 1
    ):
        raise ValueError(
            "Too few tokens. Reserve one lookahead and enough held-out batches."
        )
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    if gpu and not torch.cuda.is_bf16_supported():
        raise ValueError("The GPU path uses bfloat16.")
    torch.manual_seed(args.seed)
    model = GPT(cfg).to(device)
    groups = [
        {
            "params": [p for p in model.parameters() if (p.ndim >= 2) == matrix],
            "weight_decay": 0.1 if matrix else 0.0,
        }
        for matrix in (True, False)
    ]
    opt = torch.optim.AdamW(groups, lr=6e-4, betas=(0.9, 0.95))
    signature = {
        a: str(getattr(args, a))
        for a in ("train", "val", "seed", "batch", "smoke", "updates", "accumulate")
    }
    checkpoint = args.out / "last.pt"
    start = 0
    if args.resume:
        record = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if signature != record["args"]:
            raise ValueError("Resume with the same run configuration and data.")
        model.load_state_dict(record["model"])
        opt.load_state_dict(record["optimizer"])
        start = record["step"]
        del record
    else:
        args.out.mkdir(parents=True, exist_ok=False)
    train_it = sequence(train, b, t, start * per)
    net = torch.compile(model) if args.compile else model
    print(
        sum(p.numel() for p in model.parameters()), "parameters,", per, "targets/update"
    )

    def loss(pair):
        x, y = (a.to(device) for a in pair)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=gpu):
            return F.cross_entropy(net(x).flatten(0, 1), y.flatten())

    stop = min(start + args.stop_after, args.updates)
    with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as f:
        for i in range(start, stop):
            model.train()
            if gpu:
                torch.cuda.synchronize()
            tic = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            total = torch.zeros((), device=device)
            for _ in range(k):
                micro = loss(next(train_it)) / k
                total += micro.detach()
                micro.backward()
            grad = nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            lr = 6e-4 * schedule(i, args.updates, min(715, args.updates // 10))
            for group in opt.param_groups:
                group["lr"] = lr
            opt.step()
            if gpu:
                torch.cuda.synchronize()
            row = {
                "step": i + 1,
                "tokens": (i + 1) * per,
                "seconds": time.perf_counter() - tic,
                "lr": lr,
                "train": total.item(),
                "grad": grad.item(),
            }
            if (i + 1) % args.evaluate_every == 0 or i + 1 == stop:
                model.eval()
                valid = sequence(val, b, t)
                with torch.inference_mode():
                    row["val"] = (
                        torch.stack(
                            [loss(next(valid)) for _ in range(args.val_batches)]
                        )
                        .mean()
                        .item()
                    )
                tmp = args.out / "next.tmp"
                torch.save(
                    {
                        "step": i + 1,
                        "optimizer": opt.state_dict(),
                        "model": model.state_dict(),
                        "args": signature,
                    },
                    tmp,
                )
                tmp.replace(checkpoint)
            print(row, flush=True)
            print(json.dumps(row), file=f, flush=True)
    if args.hellaswag:
        if small:
            raise ValueError("The smoke model has a different vocabulary.")
        print(hellaswag(model, args.hellaswag))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "val", "hellaswag"):
        parser.add_argument("--" + key, type=Path)
    for key in ("compile", "smoke", "resume"):
        parser.add_argument("--" + key, action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "large")
    for key, n in [
        ("updates", 5),
        ("stop-after", 1000000),
        ("evaluate-every", 100),
        ("val-batches", 4),
        ("seed", 41),
        ("batch", 2),
        ("accumulate", 2),
    ]:
        parser.add_argument("--" + key, type=int, default=n)
    run(parser.parse_args())
