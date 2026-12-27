"""Stage 6 forward-only teaching kernel. Triton is optional for the CPU reference."""

import os

import torch


def reference(x, gain, eps=1e-6):
    a = x.float()
    inverse = (a.square().mean(-1, keepdim=True) + eps).rsqrt()
    return (a * inverse * gain.float()).to(x.dtype)


def blocked(x, gain, eps=1e-6):
    """Pad memory lanes and reduce across the next power of two on the CPU."""
    width = x.shape[-1]
    size = 1 << (width - 1).bit_length()
    padded = torch.nn.functional.pad(x.float(), (0, size - width))
    factor = (padded.square().sum(-1, keepdim=True) / width + eps).rsqrt()
    return (padded[..., :width] * factor * gain.float()).to(x.dtype)


def make_kernel():
    """Only import Triton when explicitly requested."""
    import triton
    import triton.language as tl

    @triton.jit
    def rms_row(X, G, Y, width, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        j = tl.arange(0, BLOCK)
        live = j < width
        index = row * width + j
        x = tl.load(X + index, mask=live, other=0.0).to(tl.float32)
        g = tl.load(G + j, mask=live, other=0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
        tl.store(Y + index, x * inv * g, mask=live)

    return rms_row


def check_inputs(x, gain):
    if x.ndim != 2 or gain.shape != (x.shape[1],) or x.device != gain.device:
        raise ValueError("Use a matrix and one gain per column on the same device.")
    if not x.is_contiguous() or not gain.is_contiguous():
        raise ValueError("The row address formula requires contiguous inputs.")
    if not x.is_floating_point() or not gain.is_floating_point():
        raise ValueError("Use floating-point inputs.")
    if not 0 < x.shape[1] <= 4096 or x.shape[0] < 1:
        raise ValueError("This small kernel covers positive widths through 4096.")
    if x.requires_grad or gain.requires_grad:
        raise ValueError("This demonstration has no custom backward pass.")


def launcher():
    import triton

    kernel = make_kernel()

    def rms(x, gain, eps=1e-6):
        check_inputs(x, gain)
        if not x.is_cuda and os.getenv("TRITON_INTERPRET") != "1":
            raise ValueError(
                "Choose a CUDA tensor or start Python with TRITON_INTERPRET=1."
            )
        y = torch.empty_like(x)
        rows, width = x.shape
        kernel[(rows,)](x, gain, y, width, eps, BLOCK=triton.next_power_of_2(width))
        return y

    return rms


def compare(device="cpu"):
    rms = launcher()
    for width in (1, 3, 64, 100, 513, 1024):
        x = torch.randn(13, width, device=device)
        x[0].zero_()
        gain = torch.randn(width, device=device)
        torch.testing.assert_close(
            rms(x, gain), reference(x, gain), atol=3e-6, rtol=2e-5
        )
    return "Passed six widths including an all-zero row."


if __name__ == "__main__":
    print(compare("cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"))
