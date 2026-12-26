# How to study

No videos. Every concept is explained inside the notebooks, next to the code.

## Start

```bash
uv sync               # once
uv run jupyter lab    # opens in your browser
```

Open `stage1/01_autograd.ipynb` and run it top to bottom (Shift+Enter).
You can also open the notebooks in VS Code (pick the `.venv` Python as the kernel).

## How each notebook works

- Text explains a concept, then a **✏️ EXERCISE** cell asks you to write code. Replace `raise NotImplementedError`.
- The cell after it **checks your answer**: ✅ means move on, ❌ tells you what's wrong.
- Stuck? Open the **▸ Hint** under the exercise. Still stuck? Ask Claude about that exercise.
- Don't open `stage1/checks.py`. It contains the answers.
- In **05c**, make a prediction and write a reason before running the check. Keep your first answer so you can compare it with the measured change. The [standalone worksheet](docs/notes/05c-backprop-worksheet.pdf) walks through the first example and has worked answers on page 6.

## The path

| # | Notebook | You build | Time |
|---|----------|-----------|------|
| 1 | `stage1/01_autograd.ipynb` | an autograd engine + a tiny neural net | 3–5 h |
| 2 | `stage1/02_bigram.ipynb` | first language model: counting, then neural | 2–3 h |
| 3 | `stage1/03_mlp.ipynb` | an MLP language model with embeddings | 3–4 h |
| 4 | `stage1/04_diagnostics.ipynb` | plots that explain why training breaks | 3–4 h |
| 5 | `stage1/05_backprop_ninja.ipynb` | every gradient by hand | 4–6 h |
| 5b | [05b · Backprop by hand](stage1/05b_backprop_clean.ipynb) | a shorter route through the MLP, cross-entropy and LayerNorm | 1.5–2.5 h |
| 5c | [05c · Backprop by prediction](stage1/05c_backprop_by_prediction.ipynb) | predict how one change moves the loss, then test your reasoning on a new layer | 50–70 min |
| 6 | `stage2/01_bpe_tokenizer.ipynb` | UTF-8 Byte Pair Encoding tokenizer (`train`, `encode`, `decode`) | 2–3 h |
| 7 | `stage2/02_self_attention.ipynb` | causal mask, Q/K/V, $\sqrt{d_k}$ scaling, vectorized Multi-Head Attention | 3–4 h |
| 8 | `stage2/03_transformer_block.ipynb` | positional encodings, LayerNorm, residual streams, GELU MLP, Transformer block | 3–4 h |
| 9 | `stage2/04_gpt_from_scratch.ipynb` | full GPT, weight tying, AdamW + warmup/cosine + grad clip, Shakespeare training & top-k sampling | 3–5 h |

For backprop, choose **05** or **05b**. If you find yourself guessing from shapes, try **05c** at any point and then return to the exercise you paused.

## Optional: see where you're heading

`./day1/run.sh small` trains a small GPT on Shakespeare in ~70 seconds using Karpathy's nanoGPT, so you can see
the destination. It's not required for the notebooks.

## Habit

After each training run you do, add a line to `runs.md`: what you changed and the val loss.
