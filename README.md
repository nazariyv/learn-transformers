# Learning Transformers

> **👉 Start here: [STUDY.md](STUDY.md)** is the step-by-step checklist. This README is the long-term plan.

Since you know the math, the fastest way in is to build the pieces yourself and train them on your own GPU. Your RTX 5090 (32 GB) is enough for almost everything below, including a full GPT-2-small reproduction. One setup note: use a PyTorch build made for CUDA 12.8 or newer, because older builds don't support the 5090.

## Day 1: run a working pipeline first

Clone Karpathy's **nanoGPT** (or the newer **nanochat**) and train the small character-level Shakespeare model. It takes a few minutes. The goal is to see the whole loop work (data, model, training, sampling) before you rebuild each piece. You also get a baseline number to compare your own code against later.

## Stage 1: backprop and training basics (about 1 week)

- Write a small autograd engine for scalars (like micrograd), then a character-level model: first a bigram, then an MLP.
- Do Karpathy's "backprop ninja" exercise: work out the gradients by hand for a 2-layer net with normalization, and check them against PyTorch to about 1e-6.
- Plot activation and gradient statistics at initialization, and break training on purpose (bad init, learning rate too high).
- **Done when:** you can explain why a run diverges by looking at those plots.

## Stage 2: GPT from scratch (2–3 weeks)

- Write your own BPE tokenizer and check it against tiktoken.
- Write attention, the causal mask, LayerNorm, residual connections, the training loop with AdamW, warmup and cosine decay, and gradient clipping.
- Before each real run, train on one batch until the loss is near zero. This catches most bugs.
- Then reproduce **GPT-2 124M on FineWeb-Edu (about 10B tokens)** and evaluate on HellaSwag. Expect roughly a day of training on the 5090.
- **Done when:** your validation loss and HellaSwag score match published nanoGPT/llm.c numbers.

## Stage 3: turn it into a modern architecture (2–3 weeks)

This is where you learn what current models actually do. Add one change at a time, train each version on the same token budget, and compare validation loss:

- RoPE, RMSNorm, SwiGLU, grouped-query attention, QK-norm, removing biases
- bf16, `torch.compile`, FlashAttention through `F.scaled_dot_product_attention`
- A KV cache for generation
- Optimizer and schedule: AdamW vs Muon, cosine vs warmup-stable-decay

Use **modded-nanogpt** (the GPT-2 "speedrun" repo) as your reference. Each change there is documented with how much it helped. Try to get close to their time-to-target-loss on one GPU.

## Stage 4: scaling experiments (1–2 weeks)

This will feel familiar from quant work. Train a grid of model sizes and token counts, fit your own scaling-law curve, and compare it with Chinchilla. Then try μP and see if a learning rate tuned on a small model carries over to a larger one.

## Stage 5: post-training (2–3 weeks)

- Take a small open base model (0.5–1.5B parameters fits on the 5090) and do supervised fine-tuning on chat data, first full fine-tuning and then LoRA.
- Run DPO on preference pairs.
- Run GRPO-style reinforcement learning on tasks with answers you can check automatically, such as grade-school math. This is how current reasoning models are trained (see the DeepSeek-R1 paper).
- Build a small evaluation harness first so you can measure each step.

## Stage 6: pick a branch based on your interests

- **Inference and systems:** quantization (int8/int4), batching, speculative decoding, a fused kernel in Triton, or a Rust inference engine with `candle`. This fits your Rust background and your AI company.
- **Mixture of experts:** add MoE layers to your model and deal with load balancing (DeepSeek-V3 paper).
- **Interpretability:** train sparse autoencoders on your own model's activations.

## What separates intermediate from expert (and where you build it)

Stage 1 kills the black box (autograd, loss, embeddings, init, normalization, gradients) in 15-second CPU runs so nothing later feels like magic. Here is the gap between **solid intermediate** (after Stage 1) and **genuine expert** in modern deep learning / LLMs — and where each piece lives in this plan:

1. **Modern architectures** — Self-attention, RoPE, RMSNorm, SwiGLU, GQA, and Mixture of Experts (MoE + load balancing). *(Stages 2, 3, and 6.)*
2. **Real optimization at scale** — `AdamW` / `Muon`, warmup + cosine/WSD schedules, gradient clipping & accumulation, mixed precision (`bf16`/`fp8`), and diagnosing loss spikes on multi-billion-token runs. *(Stages 2 and 3.)*
3. **GPU systems & inference** — HBM vs. SRAM bottlenecks, why FlashAttention is fast, `torch.compile`, KV-caching, quantization (`int8`/`int4`), Triton kernels, and multi-GPU parallelism (DDP / FSDP / tensor parallel). *(Stages 3 and 6.)*
4. **Data & scaling laws** — Chinchilla compute-optimal tradeoffs, μP (tuning hyperparameters on a tiny model so they transfer to a 70B model), and data filtering/mixtures (often bigger gains than architecture tweaks!). *(Stage 4.)*
5. **Post-training & RL** — SFT, LoRA, DPO, and verifiable-reward RL (GRPO — how reasoning models like R1 are trained), plus building trustworthy, leak-free eval harnesses. *(Stage 5.)*
6. **Battle scars** — debugging real runs on real datasets where nothing crashes, loss just silently plateaus `0.15` too high. You can't get that from toy notebooks; you get it by training real models on your 5090.

## Resources

- **Stanford CS336 (Language Modeling from Scratch):** the assignments are public and cover almost exactly this path: tokenizer, transformer, systems, scaling, data, alignment. If you want one structured course to follow, use this one.
- **Karpathy's "Neural Networks: Zero to Hero"** videos for Stages 1–2, plus his nanoGPT, nanochat and llm.c repos
- **Sebastian Raschka, *Build a Large Language Model (From Scratch)*** if you want a book alongside
- **Papers, in order:** Attention Is All You Need, GPT-2, Chinchilla, the Llama 2/3 reports, DeepSeek-V3, DeepSeek-R1

## Habits that save the most time

Keep a log of every run with its config, change one thing per experiment, keep the evaluation set fixed, and watch for evaluation data leaking into training, the same way you would with lookahead bias in a backtest.

Full-time, this takes about 3 months. Stages 1–3 are the core. After those, papers and new architectures are much easier to follow. My knowledge goes up to mid-2026, so check modded-nanogpt and recent model reports for anything newer when you get to Stage 3.
