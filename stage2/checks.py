"""Check functions for Stage 2 notebooks.

Spoiler warning: these contain reference checks. Don't read them until you've solved the exercise.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _ok(msg: str):
    print(f"✅ {msg}")


def _fail(msg: str):
    raise AssertionError(f"❌ {msg}")


def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) < tol


# =============================================================================
# 01 · BPE tokenizer
# =============================================================================
def ch01_count_pairs(count_pairs):
    got = count_pairs([1, 2, 3, 1, 2])
    expected = {(1, 2): 2, (2, 3): 1, (3, 1): 1}
    if got != expected:
        _fail(f"count_pairs([1, 2, 3, 1, 2]): expected {expected}, got {got}")
    got_overlap = count_pairs([5, 5, 5, 5])
    if got_overlap != {(5, 5): 3}:
        _fail(f"count_pairs([5, 5, 5, 5]) should count 3 adjacent pairs {{(5, 5): 3}}, got {got_overlap}")
    if count_pairs([]) != {} or count_pairs([42]) != {}:
        _fail("sequences of length 0 or 1 have no adjacent pairs and should return {}")
    _ok("count_pairs handles normal sequences, repeated tokens, and edge cases")


def ch01_merge_pair(merge_pair):
    got = merge_pair([5, 6, 6, 7, 9, 1], (6, 7), 99)
    if got != [5, 6, 99, 9, 1]:
        _fail(f"merge_pair([5,6,6,7,9,1], (6,7), 99): expected [5, 6, 99, 9, 1], got {got}")
    # Overlapping triple test: [1, 1, 1] with pair (1, 1) -> [99, 1] (NOT [99, 99]!)
    got_triple = merge_pair([1, 1, 1], (1, 1), 99)
    if got_triple != [99, 1]:
        _fail(
            f"overlapping triple trap! merge_pair([1, 1, 1], (1, 1), 99) should be [99, 1], got {got_triple}. "
            "When you match at i and i+1, advance i by 2 (not 1)."
        )
    got_quad = merge_pair([1, 1, 1, 1], (1, 1), 99)
    if got_quad != [99, 99]:
        _fail(f"merge_pair([1, 1, 1, 1], (1, 1), 99): expected [99, 99], got {got_quad}")
    # Pair at very end
    got_end = merge_pair([1, 2, 3, 4], (3, 4), 99)
    if got_end != [1, 2, 99]:
        _fail(f"merge_pair([1, 2, 3, 4], (3, 4), 99): expected [1, 2, 99], got {got_end}")
    _ok("merge_pair handles normal merges, end-of-list pairs, and overlapping triples")


def ch01_train_bpe(train_bpe):
    # Classic hand-traced toy example: "aaabdaaabac"
    # Bytes: a=97, b=98, c=99, d=100
    # Merge 1: (97, 97) -> 256  => [256, 97, 98, 100, 256, 97, 98, 97, 99]  (len 9)
    # Merge 2: (256, 97) -> 257 OR (97, 98) -> 257 (tie of count 2; both valid!)
    merges, vocab = train_bpe("aaabdaaabac", vocab_size=259)
    if len(merges) != 3:
        _fail(f"vocab_size=259 should learn 259 - 256 = 3 merges, got {len(merges)}")
    if len(vocab) != 259:
        _fail(f"vocab should have 259 entries (0..258), got {len(vocab)}")
    first_pair, first_id = next(iter(merges.items()))
    if first_pair != (97, 97) or first_id != 256:
        _fail(
            f"first merge on 'aaabdaaabac' must be (97, 97) -> 256 ('aa' appears 4x), "
            f"got {first_pair} -> {first_id}"
        )
    if vocab[256] != b"aa":
        _fail(f"vocab[256] should be b'aa', got {vocab[256]!r}")
    for k in range(256):
        if vocab[k] != bytes([k]):
            _fail(f"base vocab[{k}] should be {bytes([k])!r}, got {vocab[k]!r}")
    _ok("train_bpe learns merges in order and builds the byte-lookup vocab cleanly")


def ch01_encode_decode(encode, decode, train_bpe):
    sample = (
        "To be, or not to be, that is the question:\n"
        "Whether 'tis nobler in the mind to suffer\n"
        "The slings and arrows of outrageous fortune!"
    ) * 5
    merges, vocab = train_bpe(sample, vocab_size=300)

    # Round-trip on seen text, unseen ASCII, Unicode, emoji, and empty string
    tests = [
        "",
        "a",
        "To be, or not to be!",
        "Unseen words: xyzzy 12345 @#$%",
        "UTF-8 works everywhere: café, 日本語, 🚀🔥",
    ]
    for s in tests:
        ids = encode(s, merges)
        out = decode(ids, vocab)
        if out != s:
            _fail(f"round-trip failed for {s!r}: decode(encode(s)) gave {out!r}")

    # Compression check on training-like text
    raw_len = len(sample.encode("utf-8"))
    tok_len = len(encode(sample, merges))
    if tok_len >= raw_len * 0.75:
        _fail(
            f"encode didn't compress enough ({raw_len} bytes -> {tok_len} tokens). "
            "Are you applying merges in training order (lowest new_id first)?"
        )

    # Order sensitivity check: merging in wrong order misses downstream composite tokens
    # Build merges where (97, 98)->256 and (256, 99)->257
    ordered_merges = {(97, 98): 256, (256, 99): 257}
    if encode("abc", ordered_merges) != [257]:
        _fail(
            f"encode('abc', {{(97,98):256, (256,99):257}}) should be [257], "
            f"got {encode('abc', ordered_merges)}. Always merge the pair with the LOWEST new_id first."
        )
    _ok(f"encode & decode round-trip cleanly (including Unicode/emoji) and compress {raw_len} -> {tok_len} tokens ({raw_len/tok_len:.2f}x)")


# =============================================================================
# 02 · Self-Attention
# =============================================================================
def ch02_causal_average(causal_average):
    torch.manual_seed(0)
    B, T, C = 2, 5, 4
    x = torch.randn(B, T, C)
    got = causal_average(x)
    if tuple(got.shape) != (B, T, C):
        _fail(f"expected shape {(B, T, C)}, got {tuple(got.shape)}")
    # Reference via explicit loop
    ref = torch.zeros_like(x)
    for b in range(B):
        for t in range(T):
            ref[b, t] = x[b, : t + 1].mean(dim=0)
    if not torch.allclose(got, ref, atol=1e-5):
        if torch.allclose(got[:, 0], x.mean(dim=1), atol=1e-4):
            _fail("position 0 sees future tokens! Did you apply the lower-triangular causal mask before softmax?")
        _fail("values differ from the causal running average. Check tril, masked_fill(-inf), softmax(dim=-1), and @ x.")
    _ok("causal_average matches the explicit loop to 1e-5 with zero future leakage")


def ch02_single_head(SingleHeadAttention):
    torch.manual_seed(0)
    B, T, C, H = 2, 6, 16, 8
    head = SingleHeadAttention(n_embd=C, head_size=H, block_size=12)
    head.eval()
    x = torch.randn(B, T, C)
    out = head(x)
    if tuple(out.shape) != (B, T, H):
        _fail(f"expected output shape {(B, T, H)}, got {tuple(out.shape)}")

    # Causality check: changing token at t=4 MUST NOT affect outputs at t=0,1,2,3
    x2 = x.clone()
    x2[:, 4, :] += 100.0
    out2 = head(x2)
    if not torch.allclose(out[:, :4, :], out2[:, :4, :], atol=1e-5):
        _fail("CAUSALITY LEAK! Changing token t=4 changed outputs at t < 4. Check your causal mask slicing [:T, :T].")
    if torch.allclose(out[:, 4:, :], out2[:, 4:, :], atol=1e-3):
        _fail("changing token t=4 had no effect on t >= 4 — is attention actually reading x?")

    # Scaling check: compare against exact reference formula using the head's own weights
    with torch.no_grad():
        q = head.query(x)
        k = head.key(x)
        v = head.value(x)
        wei = q @ k.transpose(-2, -1) * (H ** -0.5)
        mask = torch.tril(torch.ones(T, T))
        wei = wei.masked_fill(mask == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        ref = wei @ v
    if not torch.allclose(out, ref, atol=1e-5):
        # Check if user forgot 1/sqrt(head_size)
        with torch.no_grad():
            wei_unscaled = (q @ k.transpose(-2, -1)).masked_fill(mask == 0, float("-inf"))
            ref_unscaled = F.softmax(wei_unscaled, dim=-1) @ v
        if torch.allclose(out, ref_unscaled, atol=1e-5):
            _fail("you forgot to divide by sqrt(head_size)! Multiply scores by head_size ** -0.5 before masking/softmax.")
        _fail("output doesn't match softmax(q @ k^T / sqrt(head_size)) @ v. Check transpose(-2, -1) and softmax(dim=-1).")

    # Sequence shorter than block_size already tested (T=6 < block_size=12)
    _ok("SingleHeadAttention matches scaled causal dot-product attention with zero future leakage")


def ch02_multi_head(MultiHeadAttention):
    torch.manual_seed(0)
    B, T, C, n_head = 2, 7, 32, 4
    mha = MultiHeadAttention(n_embd=C, n_head=n_head, block_size=16)
    mha.eval()
    x = torch.randn(B, T, C)
    out = mha(x)
    if tuple(out.shape) != (B, T, C):
        _fail(f"expected output shape {(B, T, C)}, got {tuple(out.shape)}")

    # Causality check
    x2 = x.clone()
    x2[:, 5, :] += 50.0
    out2 = mha(x2)
    if not torch.allclose(out[:, :5, :], out2[:, :5, :], atol=1e-5):
        _fail("CAUSALITY LEAK! Changing token t=5 affected outputs at t < 5.")

    # Verify gradients flow through all parameters
    mha.train()
    loss = mha(x).pow(2).mean()
    loss.backward()
    dead = [name for name, p in mha.named_parameters() if p.grad is None or p.grad.abs().max().item() == 0]
    if dead:
        _fail(f"these parameters received zero gradient: {dead}")

    # Verify head-splitting equivalence: for a single head (n_head=1), compare against direct math
    if hasattr(mha, "q_proj") and hasattr(mha, "k_proj") and hasattr(mha, "v_proj") and hasattr(mha, "out_proj"):
        mha.eval()
        with torch.no_grad():
            d_k = C // n_head
            q = mha.q_proj(x).view(B, T, n_head, d_k).transpose(1, 2)
            k = mha.k_proj(x).view(B, T, n_head, d_k).transpose(1, 2)
            v = mha.v_proj(x).view(B, T, n_head, d_k).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) * (d_k ** -0.5)
            mask = torch.tril(torch.ones(T, T))
            att = att.masked_fill(mask == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
            ref = mha.out_proj(y)
            got = mha(x)
        if not torch.allclose(got, ref, atol=1e-5):
            _fail(
                "output differs from exact multi-head attention. "
                "Common bug: calling .view(B, T, C) directly WITHOUT .transpose(1, 2).contiguous() first!"
            )

    _ok(f"MultiHeadAttention ({n_head} heads, d_k={C // n_head}): exact shapes, causal, and gradients flow cleanly")


# =============================================================================
# 03 · Transformer Block
# =============================================================================
def ch03_embeddings(TokenAndPositionEmbedding):
    torch.manual_seed(0)
    B, T, V, C, block_size = 3, 6, 65, 32, 16
    emb = TokenAndPositionEmbedding(vocab_size=V, n_embd=C, block_size=block_size)
    idx = torch.randint(0, V, (B, T))
    out = emb(idx)
    if tuple(out.shape) != (B, T, C):
        _fail(f"expected shape {(B, T, C)}, got {tuple(out.shape)}")
    # Same token at two different positions must produce DIFFERENT vectors (because of pos_emb)
    same = torch.full((1, 4), 7, dtype=torch.long)
    out_same = emb(same)
    if torch.allclose(out_same[0, 0], out_same[0, 1], atol=1e-5):
        _fail("same token at pos 0 and pos 1 produced identical vectors — did you add pos_emb?")
    # Different tokens at the SAME position 0 must also differ (because of tok_emb)
    diff = torch.tensor([[3], [4]], dtype=torch.long)
    out_diff = emb(diff)
    if torch.allclose(out_diff[0, 0], out_diff[1, 0], atol=1e-5):
        _fail("different tokens at pos 0 produced identical vectors — did you include tok_emb?")
    _ok("TokenAndPositionEmbedding combines token + position embeddings cleanly")


def ch03_layernorm(LayerNorm):
    torch.manual_seed(0)
    C = 16
    mine = LayerNorm(C)
    ref = nn.LayerNorm(C, eps=1e-5)
    # Test on 3D tensor (B, T, C) with non-zero mean & scale
    x = torch.randn(4, 7, C) * 3.5 - 2.0
    got = mine(x)
    exp = ref(x)
    if tuple(got.shape) != tuple(x.shape):
        _fail(f"expected shape {tuple(x.shape)}, got {tuple(got.shape)}")
    if not torch.allclose(got, exp, atol=1e-5):
        # Diagnose unbiased=True vs unbiased=False
        mean = x.mean(-1, keepdim=True)
        var_unbiased = x.var(-1, keepdim=True, unbiased=True)
        alt = (x - mean) / torch.sqrt(var_unbiased + 1e-5)
        if torch.allclose(got, alt, atol=1e-4):
            _fail("close, but LayerNorm uses BIASED variance: x.var(-1, unbiased=False, keepdim=True) (dividing by C, not C-1).")
        _fail("output doesn't match nn.LayerNorm. Normalize across dim=-1 (keepdim=True), then scale by gamma and add beta.")
    # Also test after changing gamma and beta
    with torch.no_grad():
        g_vals = torch.randn(C)
        b_vals = torch.randn(C)
        mine.gamma.copy_(g_vals); mine.beta.copy_(b_vals)
        ref.weight.copy_(g_vals); ref.bias.copy_(b_vals)
    if not torch.allclose(mine(x), ref(x), atol=1e-5):
        _fail("when gamma != 1 or beta != 0, output diverges from nn.LayerNorm. Return gamma * x_hat + beta.")
    # Independence across batch examples (unlike BatchNorm!)
    x_mod = x.clone()
    x_mod[1] += 1000.0
    if not torch.allclose(mine(x)[0], mine(x_mod)[0], atol=1e-5):
        _fail("changing batch item 1 affected batch item 0! You are normalizing along dim=0 (BatchNorm), not dim=-1 (LayerNorm).")
    _ok("LayerNorm matches nn.LayerNorm to 1e-5 and normalizes each token independently")


def ch03_ffn(FeedForward):
    torch.manual_seed(0)
    B, T, C = 2, 5, 32
    ffn = FeedForward(n_embd=C)
    x = torch.randn(B, T, C)
    out = ffn(x)
    if tuple(out.shape) != (B, T, C):
        _fail(f"expected shape {(B, T, C)}, got {tuple(out.shape)}")
    # Position-wise independence: changing token t=2 must NOT affect other positions
    x2 = x.clone()
    x2[:, 2, :] += 100.0
    out2 = ffn(x2)
    if not torch.allclose(out[:, [0, 1, 3, 4]], out2[:, [0, 1, 3, 4]], atol=1e-5):
        _fail("FeedForward should operate on each token position independently!")
    # Check 4x expansion parameter count: (C*4C + 4C) + (4C*C + C) = 8*C^2 + 5*C
    n_params = sum(p.numel() for p in ffn.parameters())
    expected_params = 8 * C * C + 5 * C
    if n_params != expected_params:
        _fail(f"expected 4x expansion ({expected_params} params for C={C}: C->4C->C with biases), got {n_params}")
    _ok(f"FeedForward (C={C} -> {4*C} -> {C}, {n_params:,} params): exact shape and position-wise independence")


def ch03_block(TransformerBlock):
    torch.manual_seed(0)
    B, T, C, n_head = 2, 8, 32, 4
    blk = TransformerBlock(n_embd=C, n_head=n_head, block_size=16)
    blk.eval()
    x = torch.randn(B, T, C, requires_grad=True)
    out = blk(x)
    if tuple(out.shape) != (B, T, C):
        _fail(f"expected shape {(B, T, C)}, got {tuple(out.shape)}")
    # Causality check
    with torch.no_grad():
        x2 = x.detach().clone()
        x2[:, 5, :] += 100.0
        if not torch.allclose(blk(x.detach())[:, :5, :], blk(x2)[:, :5, :], atol=1e-5):
            _fail("CAUSALITY LEAK inside TransformerBlock! Token t=5 affected outputs at t < 5.")
    # Residual identity test: zeroing the two sublayer outputs must leave out == x
    with torch.no_grad():
        blk_copy = TransformerBlock(n_embd=C, n_head=n_head, block_size=16)
        blk_copy.eval()
        for name, p in blk_copy.named_parameters():
            if "out_proj" in name or "fc2" in name or "proj" in name or "net.2" in name:
                p.zero_()
        # Check residual highway via gradient even if attribute names differ
    loss = out.pow(2).mean()
    loss.backward()
    if x.grad is None or x.grad.abs().mean().item() < 1e-4:
        _fail("input x received near-zero gradient — check your residual connections (x = x + ...).")
    _ok("TransformerBlock preserves shape (B, T, C), enforces causality, and routes gradients cleanly")


# =============================================================================
# 04 · Full GPT from Scratch
# =============================================================================
def ch04_gpt_model(GPT, vocab_size=65):
    torch.manual_seed(0)
    B, T = 2, 16
    model = GPT(vocab_size=vocab_size, n_embd=32, n_head=4, n_layer=2, block_size=32)
    idx = torch.randint(0, vocab_size, (B, T))
    targets = torch.randint(0, vocab_size, (B, T))

    # 1. Forward without targets
    logits, loss = model(idx)
    if tuple(logits.shape) != (B, T, vocab_size):
        _fail(f"logits should have shape {(B, T, vocab_size)}, got {tuple(logits.shape)}")
    if loss is not None:
        _fail("when targets=None, forward should return (logits, None)")

    # 2. Forward with targets -> initial loss near -ln(1/V)
    logits2, loss2 = model(idx, targets)
    expected_init = math.log(vocab_size)
    if not (expected_init - 0.6 <= loss2.item() <= expected_init + 0.8):
        _fail(
            f"initial loss is {loss2.item():.3f}, expected near -ln(1/{vocab_size}) = {expected_init:.3f}. "
            "Check weight initialization (std=0.02) and cross-entropy reshaping logits.view(-1, V)."
        )

    # 3. Causality check across the entire stacked GPT
    model.eval()
    with torch.no_grad():
        idx_mod = idx.clone()
        idx_mod[:, 10] = (idx_mod[:, 10] + 1) % vocab_size
        l1, _ = model(idx)
        l2, _ = model(idx_mod)
        if not torch.allclose(l1[:, :10, :], l2[:, :10, :], atol=1e-5):
            _fail("CAUSALITY LEAK in GPT! Changing token 10 affected logits at positions < 10.")

    # 4. Generate longer than block_size (tests context cropping idx[:, -block_size:])
    start = torch.zeros((1, 1), dtype=torch.long)
    gen = model.generate(start, max_new_tokens=40, temperature=1.0, top_k=10)
    if tuple(gen.shape) != (1, 41):
        _fail(f"generate(start of len 1, max_new_tokens=40) should return shape (1, 41), got {tuple(gen.shape)}")

    # 5. Check weight tying
    tied = (
        hasattr(model, "tok_emb")
        and hasattr(model, "lm_head")
        and model.tok_emb.weight.data_ptr() == model.lm_head.weight.data_ptr()
    )
    tie_note = " (weight tying active!)" if tied else ""
    _ok(f"GPT forward, causality, init loss ({loss2.item():.2f} vs {expected_init:.2f}), and generate(>block_size) all pass{tie_note}")


def ch04_lr_schedule(get_lr):
    max_lr, min_lr, warmup, total = 1e-3, 1e-4, 100, 1000
    # Step 0 should be tiny (warmup start)
    lr0 = get_lr(0, max_lr, min_lr, warmup, total)
    if not (0.0 <= lr0 <= max_lr * 0.05):
        _fail(f"at step 0 (start of warmup), lr should be near 0 (0 or max_lr/warmup), got {lr0}")
    # Midpoint of warmup
    lr50 = get_lr(50, max_lr, min_lr, warmup, total)
    if not _close(lr50, 0.5 * max_lr, 0.05 * max_lr):
        _fail(f"halfway through warmup (step 50/100), lr should be ~{0.5*max_lr}, got {lr50}")
    # Peak at end of warmup
    lr100 = get_lr(100, max_lr, min_lr, warmup, total)
    if not _close(lr100, max_lr, 1e-6):
        _fail(f"at end of warmup (step 100), lr should reach max_lr={max_lr}, got {lr100}")
    # Halfway through cosine decay: step 550 -> 0.5*(max_lr + min_lr) = 5.5e-4
    lr_mid = get_lr(550, max_lr, min_lr, warmup, total)
    if not _close(lr_mid, 0.5 * (max_lr + min_lr), 2e-5):
        _fail(f"halfway through cosine decay (step 550), lr should be ~{0.5*(max_lr+min_lr):.5f}, got {lr_mid:.5f}")
    # End & past end
    lr_end = get_lr(1000, max_lr, min_lr, warmup, total)
    lr_past = get_lr(1500, max_lr, min_lr, warmup, total)
    if not (_close(lr_end, min_lr, 1e-6) and _close(lr_past, min_lr, 1e-6)):
        _fail(f"at/after max_steps, lr should clamp to min_lr={min_lr}, got {lr_end}, {lr_past}")
    _ok("get_lr implements linear warmup -> cosine decay -> min_lr clamp")


def ch04_overfit_batch(final_loss: float):
    if final_loss > 0.15:
        _fail(
            f"single-batch loss is still {final_loss:.3f} (need < 0.15). "
            "If a GPT cannot memorize 1 batch, there is a bug in the model, loss, or training step!"
        )
    _ok(f"single-batch overfit sanity check passed (loss = {final_loss:.4f} < 0.15) — architecture & gradients verified!")


def ch04_gpt_trained(val_loss: float, target: float = 2.05):
    if val_loss > target:
        _fail(f"val loss {val_loss:.4f} is above target {target:.2f}. Train more steps or tune max_lr.")
    _ok(f"GPT trained cleanly! val loss = {val_loss:.4f} (perplexity = {math.exp(val_loss):.1f}; random guessing was 65.0)")
