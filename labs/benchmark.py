"""Small timing harness shared by the attention and kernel lessons."""

import statistics
import time

import torch
import torch.nn.functional as F


def explicit(q, k, v):
    scores = q @ k.transpose(-1, -2) / (q.size(-1) ** 0.5)
    visible = torch.ones_like(scores, dtype=torch.bool).tril()
    return scores.masked_fill(~visible, -torch.inf).softmax(-1) @ v


def builtin(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


@torch.inference_mode()
def measure(fn, *args, warmup=4, repeats=11):
    """Synchronised single calls. Peak bytes are extra allocated GPU tensor memory."""
    device = args[0].device
    gpu = device.type == "cuda"
    for _ in range(warmup):
        fn(*args)
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args)
        if gpu:
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - t0) * 1000)
    extra = torch.cuda.max_memory_allocated(device) - baseline if gpu else None
    return statistics.median(times), extra


def attention(device="cpu", length=128, *, compile_model=False, low_precision=False):
    """Compare identical data. Rounded inputs use an fp32 oracle on the same inputs."""
    if (
        low_precision
        and str(device).startswith("cuda")
        and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Choose float32 on this device.")
    gen = torch.Generator().manual_seed(5)
    dtype = torch.bfloat16 if low_precision else torch.float32
    args = tuple(
        torch.randn(2, 4, length, 64, generator=gen).to(device, dtype) for _ in range(3)
    )
    ref = explicit(*(x.float() for x in args))
    methods = {"explicit": explicit, "SDPA": builtin}
    if compile_model:
        methods["compiled SDPA"] = torch.compile(builtin)
    rows = []
    with torch.inference_mode():
        for name, fn in methods.items():
            out = fn(*args)
            err = (out.float() - ref).abs().max().item()
            ms, peak = measure(fn, *args)
            rows.append((name, ms, peak, err))
    return rows
