"""Check functions for Stage 2 notebooks.

Spoiler warning: these contain reference checks. Don't read them until you've solved the exercise.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


def _ok(msg: str):
    print(f"✅ {msg}")


def _fail(msg: str):
    raise AssertionError(f"❌ {msg}")


def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) < tol


def attempt(check, *args, **kwargs) -> bool:
    """Let an unfinished exercise stay open on Run All. Real failures still raise."""
    try:
        check(*args, **kwargs)
    except NotImplementedError as error:
        if not str(error).startswith("Exercise "):
            raise
        print(f"Open · {error}")
        return False
    return True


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
    if list(count_pairs([90, 10, 30, 10, 30])) != [(90, 10), (10, 30), (30, 10)]:
        _fail("Preserve the order of first appearance. The first pair seen wins a tie during training.")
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
    merges, vocab = train_bpe("Speak, speak.", vocab_size=259)
    if len(merges) != 3:
        _fail(f"vocab_size=259 should learn 259 - 256 = 3 merges, got {len(merges)}")
    if len(vocab) != 259:
        _fail(f"vocab should have 259 entries (0..258), got {len(vocab)}")
    # Match the notebook's first-seen tie rule so the later traces reproduce.
    expected = [((112, 101), b"pe"), ((256, 97), b"pea"), ((257, 107), b"peak")]
    for new_id, (pair, piece) in enumerate(expected, start=256):
        if merges.get(pair) != new_id:
            _fail(
                f"Round {new_id - 255} on 'Speak, speak.' should join {pair} into ID {new_id}. "
                "Recount on the current tokens. When counts tie, use the first pair seen from the left."
            )
        if vocab.get(new_id) != piece:
            _fail(f"vocab[{new_id}] should be {piece!r}. Join the bytes of the two input IDs.")
    for k in range(256):
        if vocab[k] != bytes([k]):
            _fail(f"base vocab[{k}] should be {bytes([k])!r}, got {vocab[k]!r}")
    if train_bpe("I", vocab_size=260)[0]:
        _fail("A single byte has no pair. Stop even if there is room in the vocabulary.")
    _ok("The three rules reproduce 'pe', 'pea' and 'peak'. All 256 base bytes are still available.")


def ch01_decode(decode):
    vocab = {i: bytes([i]) for i in range(256)}
    vocab[256] = b"caf\xc3"
    if decode([256, 169], vocab) != "café":
        _fail("The final byte of the first piece begins é. Join the raw bytes before decoding.")
    if decode([195], vocab) != "\ufffd" or decode([], vocab) != "":
        _fail("An incomplete final character needs errors='replace'. Empty input should give empty text.")
    _ok("Decoding joins bytes before interpreting UTF-8, even across a token boundary.")


def ch01_encode_decode(encode, decode, train_bpe):
    # As in "hear me speak", with just the three relevant rules renumbered.
    # "me" is both earlier in the input and more frequent, but "e " has priority.
    ordered_merges = {(101, 32): 256, (109, 256): 257, (109, 101): 258}
    got = encode("me me", ordered_merges)
    if got != [257, 258]:
        _fail(
            f"With 'e ' → 256, 'm' + 'e ' → 257 and 'me' → 258, encode('me me') gave {got}. "
            "Expected [257, 258]. Choose the earliest learned rule that fits, then look again."
        )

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

    line_rules, _ = train_bpe("Speak, speak.", vocab_size=259)
    if encode("Sp", line_rules) != [83, 112] or encode("Speak", line_rules) != [83, 258]:
        _fail("Encode the supplied text alone. A longer input can change where the last token ends.")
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
        allowed = torch.ones(T, T).tril()
        column_weights = allowed / allowed.sum(dim=0, keepdim=True)
        if torch.allclose(got, column_weights @ x, atol=1e-5):
            _fail(
                "The columns sum to one. Each row should instead divide its weight among visible sources. "
                "For example, row 0 must put all its weight on position 0."
            )
        _fail("values differ from the causal running average. Check tril, masked_fill(-inf), softmax(dim=-1), and @ x.")
    _ok("causal_average matches the explicit loop to 1e-5 with zero future leakage")


def ch02_attention_weights(attention_weights):
    # In the worked row the hidden key would win without a causal mask.
    query = torch.tensor([[[0.0], [1.0], [0.0]]])
    key = torch.tensor([[[math.log(3)], [0.0], [math.log(9)]]])
    allowed = torch.ones(3, 3, dtype=torch.bool).tril()
    weights = attention_weights(query, key, allowed)
    if weights.shape != (1, 3, 3):
        _fail("Return one weight per reader and source. The final multiplication by values comes later.")
    if not torch.allclose(weights[0, 1], torch.tensor([0.75, 0.25, 0.0]), atol=1e-6):
        if torch.allclose(weights.sum(dim=-2), torch.ones(1, 3), atol=1e-6):
            _fail("Your columns sum to one. Hold a reader fixed and normalise over its possible sources.")
        _fail("After Sp the visible odds are 3 to 1. Mask the e before normalising each reader's row.")
    # Distinguish reading the supplied mask from always constructing a triangle.
    only_self = torch.eye(3, dtype=torch.bool)
    if not torch.allclose(attention_weights(query, key, only_self)[0], only_self.float()):
        _fail("Use the supplied allowed table. When only the diagonal is visible, each reader gets itself.")

    rng = torch.Generator().manual_seed(11)
    for shape in ((2, 5, 4), (2, 3, 5, 4)):
        q, k = (torch.randn(shape, generator=rng) for _ in range(2))
        allowed = torch.ones(5, 5, dtype=torch.bool).tril()
        got = attention_weights(q, k, allowed)
        # Compute one reader at a time using elementwise products.
        for t in range(5):
            dots = (q[..., t:t+1, :] * k[..., :t+1, :]).sum(-1)
            expected = F.pad((dots / math.sqrt(4)).softmax(-1), (0, 4 - t))
            if not torch.allclose(got[..., t, :], expected, atol=1e-6):
                _fail(f"Reader {t} at width 4 has the wrong weights. Divide by sqrt(4) and sum over sources.")
    _ok("Each query distributes one unit of weight over visible keys, independently in each head.")


def ch02_single_head(SingleHeadAttention):
    torch.manual_seed(0)
    B, T, C, H = 2, 6, 16, 8
    head = SingleHeadAttention(n_embd=C, head_size=H, block_size=12)
    head.eval()
    x = torch.randn(B, T, C)
    out = head(x)
    if tuple(out.shape) != (B, T, H):
        _fail(f"expected output shape {(B, T, H)}, got {tuple(out.shape)}")
    if not torch.allclose(out[:, 0], head.value(x[:, 0]), atol=1e-5):
        _fail("The first reader has only one possible source. Its output must be the first value.")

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
        _fail("Token 5 changed earlier rows. Check the mask and restore the position axis before joining heads.")
    if not all(hasattr(mha, name) for name in ("q_proj", "k_proj", "v_proj", "out_proj", "tril")):
        _fail("Expose q_proj, k_proj, v_proj, out_proj and tril so the attention map can inspect them.")
    if mha.tril.shape != (1, 1, 16, 16):
        _fail("Use two singleton dimensions on the mask so it can be sliced and shared across heads and snippets.")

    # Verify gradients flow through all parameters
    mha.train()
    loss = mha(x).pow(2).mean()
    loss.backward()
    dead = [name for name, p in mha.named_parameters() if p.grad is None or p.grad.abs().max().item() == 0]
    if dead:
        _fail(f"these parameters received zero gradient: {dead}")

    # Compare every head against the scaled, masked calculation before joining the results.
    mha.eval()
    with torch.no_grad():
        d_k = C // n_head
        q = mha.q_proj(x).view(B, T, n_head, d_k).transpose(1, 2)
        k = mha.k_proj(x).view(B, T, n_head, d_k).transpose(1, 2)
        v = mha.v_proj(x).view(B, T, n_head, d_k).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)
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
    expected = emb.tok_emb(idx) + emb.pos_emb(torch.arange(T))
    if not torch.allclose(out, expected, atol=1e-5):
        _fail("For each position t, add its slot vector pos_emb(t) to the vector for the token at idx[b, t].")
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
    if not torch.allclose(mine(torch.full_like(x, 5)), torch.zeros_like(x), atol=1e-6):
        _fail("For a constant row, centring gives zero. Keep eps inside the square root.")
    changed = x.clone()
    changed[:, -1, 0] += 5.0
    if not torch.allclose(mine(changed)[:, :-1], got[:, :-1], atol=1e-5):
        _fail("The final token changed earlier outputs. Only features of the current token enter its statistics.")
    if tuple(got.shape) != tuple(x.shape):
        _fail(f"expected shape {tuple(x.shape)}, got {tuple(got.shape)}")
    if not torch.allclose(got, exp, atol=1e-5):
        # Diagnose unbiased=True vs unbiased=False
        mean = x.mean(-1, keepdim=True)
        var_unbiased = x.var(-1, keepdim=True, unbiased=True)
        alt = (x - mean) / torch.sqrt(var_unbiased + 1e-5)
        if torch.allclose(got, alt, atol=1e-4):
            _fail("You divided by C - 1. This row contains all C features to normalise. Use unbiased=False.")
        _fail("output doesn't match nn.LayerNorm. Normalize across dim=-1 (keepdim=True), then scale by gamma and add beta.")
    # Also test after changing gamma and beta
    with torch.no_grad():
        g_vals = torch.randn(C)
        b_vals = torch.randn(C)
        mine.gamma.copy_(g_vals)
        mine.beta.copy_(b_vals)
        ref.weight.copy_(g_vals)
        ref.bias.copy_(b_vals)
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
    if not torch.allclose(out, ffn.fc2(F.gelu(ffn.fc1(x))), atol=1e-5):
        _fail("The width is right. Check where you apply GELU between the two linear layers.")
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
        # A common shift across all features would disappear in pre-LayerNorm.
        x2[:, 5, 0] += 10.0
        x2[1, 5, 1] -= 6.0
        if not torch.allclose(blk(x.detach())[:, :5, :], blk(x2)[:, :5, :], atol=1e-5):
            _fail("CAUSALITY LEAK inside TransformerBlock! Token t=5 affected outputs at t < 5.")
    loss = out.pow(2).mean()
    loss.backward()
    if x.grad is None or x.grad.abs().mean().item() < 1e-4:
        _fail("input x received near-zero gradient — check your residual connections (x = x + ...).")
    with torch.no_grad():
        if blk.ln1 is blk.ln2:
            _fail("The two updates have separate LayerNorm parameters. Construct a new layer for each.")
        after_attention = x + blk.attn(blk.ln1(x))
        expected = after_attention + blk.ffn(blk.ln2(after_attention))
        for projection in (blk.attn.out_proj, blk.ffn.fc2):
            for parameter in projection.parameters():
                parameter.zero_()
        if not torch.allclose(blk(x), x, atol=1e-5):
            _fail("With both updates zero, the block should return its input. Which path carries it unchanged?")
        if not torch.allclose(out, expected, atol=1e-5):
            _fail("Check the order. The second LayerNorm and the second addition both need the updated stream.")
    _ok("The block is causal, uses the updated stream and preserves the input when both updates are zero.")


# =============================================================================
# 04 · Full GPT from Scratch
# =============================================================================
def ch04_token_loss(token_loss):
    rng = torch.Generator().manual_seed(21)
    for batch, length, vocab in ((1, 3, 7), (2, 4, 4), (3, 1, 9)):
        # A slice with a gap between rows also occurs when shortening context.
        scores = torch.randn(batch, length + 1, vocab, generator=rng)[:, :length].requires_grad_()
        y = torch.randint(vocab, (batch, length), generator=rng)
        got = token_loss(scores, y)
        expected = -scores.log_softmax(-1).gather(-1, y.unsqueeze(-1)).mean()
        if not isinstance(got, torch.Tensor) or got.ndim != 0 or not torch.allclose(got, expected, atol=1e-6):
            _fail("Pair each (snippet, position) with its own target. Keep the vocabulary intact and average once.")
        if not got.requires_grad:
            _fail("The loss has the right value but lost its gradient. Return the loss tensor directly.")
        grad, = torch.autograd.grad(got, scores, allow_unused=True)
        reference = (scores.detach().softmax(-1) - F.one_hot(y, vocab)) / y.numel()
        if grad is None or not torch.allclose(grad, reference, atol=1e-6):
            _fail("Every vocabulary row needs the softmax minus its own target indicator, scaled by 1 / (B * T).")
    _ok("Each target met the correct vocabulary row, including when T and V were equal.")


def ch04_gpt_forward(GPT, vocab_size=65):
    torch.manual_seed(0)
    B, T = 2, 16
    model = GPT(vocab_size=vocab_size, n_embd=32, n_head=4, n_layer=2, block_size=32)
    if not isinstance(model.blocks, nn.ModuleList) or len(model.blocks) != 2 or model.blocks[0] is model.blocks[1]:
        _fail("Create two distinct blocks inside an nn.ModuleList. Repeating the same object shares its weights.")
    if model.tok_emb.weight is not model.lm_head.weight:
        _fail("The embedding and output head should share one parameter. Copying equal values won't tie them.")
    idx = torch.randint(0, vocab_size, (B, T))
    targets = torch.randint(0, vocab_size, (B, T))

    # 1. Forward without targets
    logits, loss = model(idx)
    if tuple(logits.shape) != (B, T, vocab_size):
        _fail(f"logits should have shape {(B, T, vocab_size)}, got {tuple(logits.shape)}")
    if loss is not None:
        _fail("when targets=None, forward should return (logits, None)")
    with torch.no_grad():
        hidden = model.tok_emb(idx) + model.pos_emb(torch.arange(T))
        for block in model.blocks:
            hidden = block(hidden)
        expected_logits = model.lm_head(model.ln_f(hidden))
        if not torch.allclose(logits, expected_logits, atol=1e-5):
            _fail("Trace one token through both embeddings, every block, the final LayerNorm and the output head.")

    # Check target alignment independently of the approximate initial loss.
    with_targets, loss2 = model(idx, targets)
    if not torch.allclose(with_targets, logits, atol=1e-5):
        _fail("Supplying targets should only add a loss. The logits must stay the same with dropout disabled.")
    if loss2 is None or loss2.ndim != 0:
        _fail("With targets, return a single mean loss over all B * T positions.")
    per_row = -F.log_softmax(with_targets, dim=-1).gather(-1, targets.unsqueeze(-1))
    if not torch.allclose(loss2, per_row.mean(), atol=1e-5):
        _fail("Pair logits[b, t] with targets[b, t] and average the losses over B * T positions.")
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

    _ok(f"GPT passes the forward, alignment, causality and weight-tying checks. Initial loss {loss2.item():.2f}.")


def ch04_sampling_probs(sampling_probs):
    scores = torch.tensor([[3., 0., 1., 2.], [0., 1., -1., -1.]])
    for temperature, top_k in [(1.0, None), (0.5, None), (1.7, 2), (0.8, 20), (1.0, 3)]:
        got = sampling_probs(scores.clone(), temperature=temperature, top_k=top_k)
        scaled = scores / temperature
        if top_k is not None and top_k < scores.size(1):
            thresholds = scaled.sort(descending=True).values[:, top_k - 1:top_k]
            scaled = scaled.masked_fill(scaled < thresholds, -torch.inf)
        expected = scaled.softmax(-1)
        if got.shape != scores.shape or not torch.allclose(got, expected, atol=1e-6):
            _fail(f"Check temperature={temperature}, top_k={top_k}. Each row needs its own cutoff. Keep all ties.")
    _ok("Temperature changes the odds. Top-k filters and renormalises each snippet independently.")


def ch04_sample_tokens(sample_tokens):
    """Test the moving window independently of the learner's GPT."""
    class NextInteger(nn.Module):
        block_size = 3

        def __init__(self):
            super().__init__()
            self.windows = []

        def forward(self, idx):
            if self.training or torch.is_grad_enabled():
                _fail("Use model.eval() to disable dropout and torch.no_grad() to skip gradient tracking.")
            self.windows.append(idx.clone())
            # The only possible next ID after j is (j + 1) modulo 7.
            allowed = F.one_hot((idx + 1) % 7, num_classes=7).bool()
            return torch.zeros_like(allowed, dtype=torch.float).masked_fill(~allowed, -torch.inf), None

    model = NextInteger()
    prompt = torch.tensor([[4, 5], [0, 1]])
    expected = torch.tensor([[4, 5, 6, 0, 1, 2], [0, 1, 2, 3, 4, 5]])
    got = sample_tokens(model, prompt, max_new_tokens=4)
    if len(model.windows) != 4:
        _fail("Each new token needs a fresh prediction based on the text so far.")
    for step, window in enumerate(model.windows):
        end = prompt.size(1) + step
        if not torch.equal(window, expected[:, max(0, end - model.block_size):end]):
            _fail(f"At draw {step + 1}, feed the most recent three IDs of each snippet, or all if shorter.")
    if not torch.equal(got, expected):
        _fail("Use the last row to append one ID per snippet. Return the full prompt and all the new IDs.")
    _ok("The window advances one position per draw while the returned sequence keeps the full prompt.")


def ch04_generation(GPT, vocab_size=65):
    torch.manual_seed(0)
    model = GPT(vocab_size=vocab_size, n_embd=32, n_head=4, n_layer=2, block_size=8)
    idx = torch.randint(0, vocab_size, (2, 16))
    start = torch.zeros((1, 1), dtype=torch.long)
    gen = model.generate(start, max_new_tokens=40, temperature=1.0, top_k=10)
    if tuple(gen.shape) != (1, 41):
        _fail(f"generate(start of len 1, max_new_tokens=40) should return shape (1, 41), got {tuple(gen.shape)}")

    # With a unique maximum, top_k=1 leaves just that token for each prompt.
    with torch.no_grad():
        prompts = idx[:, :3]
        last_scores = model(prompts)[0][:, -1]
        next_ids = model.generate(prompts, max_new_tokens=1, top_k=1)
        if not torch.equal(next_ids[:, :-1], prompts):
            _fail("Keep the entire prompt and append one new token per step.")
        chosen = last_scores.gather(1, next_ids[:, -1:])
        if not torch.equal(chosen, last_scores.amax(dim=-1, keepdim=True)):
            _fail("With top_k=1, only the highest score in the last row of each snippet may be sampled.")

        # Check every decision after the window has started moving.
        extended = model.generate(idx.clone(), max_new_tokens=3, top_k=1)
        if not torch.equal(extended[:, :idx.size(1)], idx) or extended.shape[1] != idx.size(1) + 3:
            _fail("A prompt longer than the window must still appear in full in the returned sequence.")
        for t in range(idx.size(1), extended.size(1)):
            last = model(extended[:, t - model.block_size:t])[0][:, -1]
            if not torch.equal(last.gather(1, extended[:, t:t+1]), last.amax(-1, keepdim=True)):
                _fail("Feed the most recent block_size tokens on every step. Read only the last row.")
    _ok("Generation keeps the prompt and uses the most recent context, even beyond the window.")


def ch04_gpt_model(GPT, vocab_size=65):
    """Combined check for the original exercise and previously saved solutions."""
    ch04_gpt_forward(GPT, vocab_size)
    ch04_generation(GPT, vocab_size)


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
    # Linear and cosine decay agree at both ends and at the midpoint.
    quarter = get_lr(325, max_lr, min_lr, warmup, total)
    expected = min_lr + (max_lr - min_lr) * (1 + math.sqrt(0.5)) / 2
    if not _close(quarter, expected, 1e-6):
        _fail("At step 325 a quarter of the decay has elapsed. Linear decay would also pass the midpoint check.")
    # End & past end
    lr_end = get_lr(1000, max_lr, min_lr, warmup, total)
    lr_past = get_lr(1500, max_lr, min_lr, warmup, total)
    if not (_close(lr_end, min_lr, 1e-6) and _close(lr_past, min_lr, 1e-6)):
        _fail(f"at/after max_steps, lr should clamp to min_lr={min_lr}, got {lr_end}, {lr_past}")
    _ok("get_lr implements linear warmup -> cosine decay -> min_lr clamp")


def ch04_update_weights(update_weights):
    """An exact, small step catches clipping too late and accumulating old gradients."""
    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(2))

        def forward(self, x, y):
            pred = self.w @ x
            return pred, (pred - y).square() / 2

    model = Probe()
    model.w.grad = torch.tensor([-3.0, 2.0])
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    update_weights(model, opt, torch.tensor([3.0, 4.0]), torch.tensor(-1.0))
    if not torch.allclose(model.w, torch.tensor([-0.06, -0.08]), atol=1e-6):
        _fail("Clear the previous gradients. Clip the new [3, 4] to length 1 before calling step().")
    _ok("One update cleared the old gradients, clipped the new ones and changed both weights.")


def ch04_train_step(train_step):
    """Check the integration on a stream where every successor is known."""
    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Parameter(torch.zeros(()))
            self.b = nn.Parameter(torch.zeros(()))

        def forward(self, x, y):
            if x.shape != (2, 5) or y.shape != x.shape:
                _fail("Use batch_size snippets with block_size input tokens and one target per token.")
            if not torch.equal(x + 1, y) or not torch.all(x[:, 1:] == y[:, :-1]):
                _fail("Sample adjacent inputs and targets from the supplied data using get_batch.")
            return None, 0.5 * (self.a + self.b)

    model = Probe()
    opt = torch.optim.SGD([{"params": [model.a]}, {"params": [model.b]}], lr=0.3)
    cfg = {
        "batch_size": 2, "block_size": 5, "max_lr": 0.04, "min_lr": 0.01,
        "warmup_steps": 4, "max_steps": 20,
    }
    train_step(model, opt, torch.arange(40), 2, cfg)
    if not all(_close(group["lr"], 0.02, 1e-7) for group in opt.param_groups):
        _fail("At step 2 of a four-step warmup, set every optimiser group to half the peak rate.")
    if not all(_close(p.item(), -0.01, 1e-6) for p in model.parameters()):
        _fail("Update both parameters once, using the new rate and the supplied optimiser.")
    _ok("A short step paired each input with its successor and applied the scheduled rate to both groups.")


def ch04_overfit_batch(final_loss: float):
    if not math.isfinite(final_loss) or final_loss >= 0.15:
        _fail(
            f"Single-batch loss is {final_loss:.3f}. This exercise aims for less than 0.15. "
            "Check target alignment, batch reuse and whether the optimiser updates the weights."
        )
    _ok(f"The model fitted the fixed batch (loss {final_loss:.4f}). Next, test on unseen text.")


def ch04_gpt_trained(val_loss: float, target: float = 2.05):
    if not math.isfinite(val_loss):
        _fail("Validation loss is non-finite. Inspect the first step where the training loss becomes non-finite.")
    if val_loss > target:
        _fail(f"val loss {val_loss:.4f} is above target {target:.2f}. Train more steps or tune max_lr.")
    _ok(f"Validation loss {val_loss:.4f} meets the reference target of {target:.2f}.")
