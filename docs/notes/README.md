# Notes: explanatory PDFs

The LaTeX source and the compiled PDF side by side, one row per note. The first four recaps are also on the
[Notes Library page](https://claude.ai/artifact/EHgCxEZ88J96og8R5kgJBG).

Build: `cd docs/notes && pdflatex <name>.tex && pdflatex <name>.tex && rm -f *.aux *.log *.out`.

| date | note | what it explains |
|---|---|---|
| 2026-12-17 | [01-autograd-recap.pdf](01-autograd-recap.pdf) ([source](01-autograd-recap.tex)) | Reminder sheet for `stage1/01_autograd.ipynb`: gradients as exchange rates, the `Value` engine, the MLP, the training loop, three ways to break it, how to read the neuron pictures, and a self-test. Orange boxes answer the questions asked along the way (what counts as a layer, what the colours mean, what makes a neuron "top"). |
| 2026-12-18 | [02-bigram-recap.pdf](02-bigram-recap.pdf) ([source](02-bigram-recap.tex)) | Reminder sheet for `stage1/02_bigram.ipynb`: counting + add-one smoothing, `keepdim=True` broadcasting trap, NLL and perplexity, step-by-step forward flow (`one_hot -> @ W -> softmax -> pick ys -> -log().mean()`), neural vs. counted convergence, temperature $T$ sampling, and a self-test. Orange boxes answer the questions asked along the way (step count, $27^k$ rows vs. 1-char `W`, `xs`/`ys` tug-of-war, what `W` stores). |
| 2026-12-19 | [03-mlp-recap.pdf](03-mlp-recap.pdf) ([source](03-mlp-recap.tex)) | Reminder sheet for `stage1/03_mlp.ipynb`: embeddings `C`, flattening `(B, 3, 10) -> (B, 30)`, hidden layer + forward flow, step-0 bugs (loss `25.9` & `70%` dead `tanh`) and Kaiming/`W2*0.01` init fix, minibatch training + `lr` decay (`val 2.13` vs. bigram `2.45`), 2D PCA embeddings, and a self-test. Orange boxes answer the questions asked along the way (raw IDs vs. `C`, letter boundaries after flattening, why Layer 2 learns logits + NLL vs. Cross-Entropy, minibatch jitter & MLP limits). |
| 2026-12-19 | [04-diagnostics-recap.pdf](04-diagnostics-recap.pdf) ([source](04-diagnostics-recap.tex)) | Reminder sheet for `stage1/04_diagnostics.ipynb`: Kaiming initialization ($\sigma = \text{gain}/\sqrt{n}$) across 10 and 50 layers, `BatchNorm1d` vs. `LayerNorm` vs. `RMSNorm`, the 4-panel diagnostic cockpit (`act_stats`, gradients, `update_ratio` target $-3$, loss), a 6-run diagnostic cheat sheet, reading the right `lr` straight off the update-ratio plot, and a self-test. |
| 2026-12-26 | [05c-backprop-worksheet.pdf](05c-backprop-worksheet.pdf) ([source](05c-backprop-worksheet.tex)) | Standalone worksheet for [05c](../../stage1/05c_backprop_by_prediction.ipynb). Start with a worked example, then predict which outputs move and trace their effects on the loss. Work through pages 1–5 before checking the reasoning on page 6. |
