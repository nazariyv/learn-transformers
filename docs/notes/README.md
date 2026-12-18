# Notes: explanatory PDFs

The LaTeX source and the compiled PDF side by side, one row per note. Every note is also on the
[Notes Library page](https://claude.ai/artifact/EHgCxEZ88J96og8R5kgJBG).

Build: `cd docs/notes && pdflatex <name>.tex && pdflatex <name>.tex && rm -f *.aux *.log *.out`.

| date | note | what it explains |
|---|---|---|
| 2026-12-17 | [01-autograd-recap.pdf](01-autograd-recap.pdf) ([source](01-autograd-recap.tex)) | Reminder sheet for `stage1/01_autograd.ipynb`: gradients as exchange rates, the `Value` engine, the MLP, the training loop, three ways to break it, how to read the neuron pictures, and a self-test. Orange boxes answer the questions asked along the way (what counts as a layer, what the colours mean, what makes a neuron "top"). |
| 2026-12-18 | [02-bigram-recap.pdf](02-bigram-recap.pdf) ([source](02-bigram-recap.tex)) | Reminder sheet for `stage1/02_bigram.ipynb`: counting + add-one smoothing, `keepdim=True` broadcasting trap, NLL and perplexity, step-by-step forward flow (`one_hot -> @ W -> softmax -> pick ys -> -log().mean()`), neural vs. counted convergence, temperature $T$ sampling, and a self-test. Orange boxes answer the questions asked along the way (step count, $27^k$ rows vs. 1-char `W`, `xs`/`ys` tug-of-war, what `W` stores). |
