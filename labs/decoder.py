"""A small, readable causal decoder shared by the language experiments.

Follow one forward pass in order: Decoder → Block → Attention → rotate.
The cache belongs to the caller. No prompt state survives inside the model.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Config:
    vocab: int = 65
    width: int = 64
    layers: int = 2
    heads: int = 4
    kv_heads: int = 2
    context: int = 128
    rotary: bool = True
    qk_norm: bool = True
    rms: bool = True
    gated: bool = True
    bias: bool = False

    @property
    def hidden(self):
        # Round the gated width to a multiple of eight.
        if self.gated:
            return 8 * round(self.width / 3)
        return 4 * self.width

    def __post_init__(self):
        if (
            min(
                self.heads,
                self.kv_heads,
                self.layers,
                self.context,
                self.vocab,
                self.width,
            )
            < 1
        ):
            raise ValueError("All sizes must be positive.")
        if self.width % (2 * self.heads) or self.heads % self.kv_heads:
            raise ValueError("Use even head width and equally sized groups of queries.")


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(width))

    def forward(self, x):
        u = x.float() if x.element_size() < 4 else x
        r = (u.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        return (self.gain * (u * r)).to(x.dtype)


def norm(cfg):
    if cfg.rms:
        return RMSNorm(cfg.width)
    return nn.LayerNorm(cfg.width, bias=cfg.bias)


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.up = nn.Linear(cfg.width, cfg.hidden, bias=cfg.bias)
        self.gate = (
            nn.Linear(cfg.width, cfg.hidden, bias=cfg.bias) if cfg.gated else None
        )
        self.down = nn.Linear(cfg.hidden, cfg.width, bias=cfg.bias)

    def forward(self, x):
        u = self.up(x)
        v = F.gelu(u) if self.gate is None else F.silu(self.gate(x)) * u
        return self.down(v)


def rotate(x, positions):
    """Rotary embedding on consecutive pairs. x has shape (B, H, T, d)."""
    half = x.shape[-1] // 2
    freq = 10000.0 ** (-torch.arange(half, device=x.device).float() / half)
    theta = positions[:, None].float() * freq
    cos, sin = theta.cos().to(x.dtype), theta.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def allowed(prefix, length, device="cpu"):
    """One row per fresh query. True means the key may be read."""
    keys = torch.arange(prefix + length, device=device)
    return keys[None, :] <= keys[prefix:, None]


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.d = d = cfg.width // cfg.heads
        self.q = nn.Linear(cfg.width, cfg.width, bias=cfg.bias)
        self.k = nn.Linear(cfg.width, cfg.kv_heads * d, bias=cfg.bias)
        self.v = nn.Linear(cfg.width, cfg.kv_heads * d, bias=cfg.bias)
        self.out = nn.Linear(cfg.width, cfg.width, bias=cfg.bias)
        self.qnorm = RMSNorm(d) if cfg.qk_norm else nn.Identity()
        self.knorm = RMSNorm(d) if cfg.qk_norm else nn.Identity()

    def forward(self, x, positions, past=None):
        b, t, _ = x.shape

        def split(proj):
            return proj(x).reshape(b, t, -1, self.d).transpose(1, 2)

        q, k, v = self.qnorm(split(self.q)), self.knorm(split(self.k)), split(self.v)
        if self.cfg.rotary:
            q, k = rotate(q, positions), rotate(k, positions)
        mask = None
        if past is not None:
            prefix = past[0].size(-2)
            k = torch.cat([past[0], k], dim=-2)
            v = torch.cat([past[1], v], dim=-2)
            if t > 1:
                mask = allowed(prefix, t, x.device)
        # Store each key only once. Materialise copies for this simple SDPA call.
        copies = self.cfg.heads // self.cfg.kv_heads
        kh, vh = k, v
        if copies != 1:
            kh = k.repeat_interleave(copies, dim=1)
            vh = v.repeat_interleave(copies, dim=1)
        y = F.scaled_dot_product_attention(
            q, kh, vh, attn_mask=mask, is_causal=past is None
        )
        return self.out(y.transpose(1, 2).reshape(b, t, -1)), (k, v)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pre_attn, self.pre_ff = norm(cfg), norm(cfg)
        self.attn, self.ff = Attention(cfg), FeedForward(cfg)

    def forward(self, x, positions, past=None):
        update, state = self.attn(self.pre_attn(x), positions, past)
        x = x + update
        return x + self.ff(self.pre_ff(x)), state


class Decoder(nn.Module):
    """Input is a batch of unpadded, equal-length prompts. Right padding is
    also safe if padded outputs are ignored. All batch rows share one offset.
    Input T is the number of *new* tokens. Return logits for just those tokens.
    """

    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.width)
        self.position = None if cfg.rotary else nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.final = norm(cfg)
        self.readout = nn.Linear(cfg.width, cfg.vocab, bias=False)
        self.apply(self.init_weights)

    def init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.5 / math.sqrt(self.cfg.width))
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids, past=None, *, cache=False):
        offset = 0
        if past is not None:
            if len(past) != len(self.blocks):
                raise ValueError("Keep one pair of key and value tensors per block.")
            offset = past[0][0].size(-2)
            expected = (
                ids.size(0),
                self.cfg.kv_heads,
                offset,
                self.cfg.width // self.cfg.heads,
            )
            if any(k.shape != expected or v.shape != expected for k, v in past):
                raise ValueError(
                    "The batch, head and prefix sizes must agree at every layer."
                )
        end = offset + ids.size(1)
        if not ids.size(1) or end > self.cfg.context:
            raise ValueError(
                f"Need at least one new token and at most {self.cfg.context} total."
            )
        positions = torch.arange(offset, end, device=ids.device)
        x = self.embed(ids)
        if self.position is not None:
            x = x + self.position(positions)
        states = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, positions, None if past is None else past[i])
            if cache:
                states.append(kv)
        logits = self.readout(self.final(x))
        return (logits, states) if cache else logits


@torch.no_grad()
def generate(model, prompt, count, *, temperature=0.0, seed=42):
    """Return the continuation only. Use equal-length, unpadded prompts."""
    if count < 1 or temperature < 0:
        raise ValueError("Use a positive length and nonnegative temperature.")
    gen = torch.Generator(device=prompt.device).manual_seed(seed)
    result, state = [], None
    step = prompt
    for _ in range(count):
        out, state = model(step, state, cache=True)
        logits = out[:, -1]
        if temperature == 0:
            step = logits.argmax(-1, keepdim=True)
        else:
            p = F.softmax(logits.float() / temperature, dim=-1)
            step = torch.multinomial(p, 1, generator=gen)
        result.append(step)
    return torch.cat(result, dim=1)
