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

## Stage 7: image and video generation (6–8 weeks)

A separate track. It needs the transformer from Stages 2–3 (image and video models are transformers too), but not Stages 4–6.
Language models predict the next token; image and video models start from pure noise and remove it step by step.
Everything below builds toward that, then toward doing it in 4 steps instead of 50.

**7.0 Probability first (1–2 weeks).** Diffusion is written in this language, so learn it before anything else:
random variables, expectation and variance, the Gaussian (normal) distribution and sampling from it, conditional probability and Bayes' rule,
maximum likelihood, KL divergence (a measure of how different two distributions are), and the **score** $\nabla_x \log p(x)$
(the direction in which data gets more likely).
Use Blitzstein & Hwang, *Introduction to Probability* (Harvard Stat 110, free lectures), chapters 1–7 and 10.

**7.1 Latents: the VAE (3–4 days).**
- Write a VAE on MNIST: encoder, decoder, the reparameterization trick, and the ELBO loss.
- Then learn why every modern image or video model runs on a compressed **latent** instead of raw pixels. The Stable Diffusion VAE shrinks each side of an image 8× and keeps 4–16 numbers per position.
- **Done when:** you can explain the two terms of the ELBO, and why blurry reconstructions are expected.

**7.2 Diffusion on small images (1 week).**
- Implement DDPM on MNIST, then CIFAR-10, with a small U-Net: add noise to the images, train the network to predict that noise, and write the sampling loop.
- Add DDIM (the same model, sampled in fewer deterministic steps).
- Add classifier-free guidance with class labels (the "guidance scale" knob in every image app).
- Papers: DDPM (Ho et al. 2020), DDIM (Song et al. 2020), classifier-free guidance (Ho & Salimans 2022), EDM (Karras et al. 2022, the best single paper on what each design choice does).
- Read alongside: Lilian Weng's post "What are diffusion models?"

**7.3 The continuous view: flow matching (1 week).** This is where your ODE background pays off.
- Score-based models as stochastic differential equations (SDEs), and the probability-flow ODE (Song et al. 2021): sampling becomes solving an ODE.
- Flow matching (Lipman et al. 2022) and rectified flow (Liu et al. 2022): blend data and noise in a straight line, $z_t = (1-t)\,x + t\,\varepsilon$, and train the network to predict the velocity along that line. Most current image and video models train this way.
- Rewrite your 7.2 model as flow matching, and sample it with Euler and Heun steps.
- Resources: the MIT 6.S184 notes, *An Introduction to Flow Matching and Diffusion Models* (Holderrieth & Erives), and Meta's *Flow Matching Guide and Code* (Lipman et al. 2024).

**7.4 Diffusion transformers and text conditioning (1–2 weeks).**
- DiT (Peebles & Xie 2023): cut the latent into patches, treat them as tokens, and feed the noise level in with adaLN-Zero.
- Train a small DiT with flow matching on latents of a small dataset, such as an ImageNet subset at 64 px.
- Text conditioning:
  - cross-attention to a text encoder: latent diffusion / Stable Diffusion (Rombach et al. 2022);
  - joint attention over text and image tokens: MM-DiT, as in Stable Diffusion 3 (Esser et al. 2024) and FLUX.
- Then fine-tune a pretrained open model with LoRA through Hugging Face `diffusers` (your Stage 5 skills carry over).

**7.5 Video (1–2 weeks).**
- A video VAE compresses time as well as space (a causal 3D VAE). Patches become space-time cubes, and full attention over all of them is why video is so expensive: count the tokens in a 5-second 720p clip.
- Read: the Sora report ("Video generation models as world simulators", 2024), HunyuanVideo (2024), and Wan 2.1/2.2 (2025).
- Run Wan 2.1 T2V-1.3B on the 5090 and read its code.
- **Done when:** you can draw the full pipeline (text encoder → DiT over noisy video latents, run for N steps → VAE decoder) and say where the time goes.

**7.6 Few-step generation (1–2 weeks).** How "50 steps" becomes "4 steps".
- Progressive distillation (Salimans & Ho 2022)
- Consistency models (Song et al. 2023) and latent consistency models
- Adversarial diffusion distillation (SDXL-Turbo, Sauer et al. 2023)
- Distribution matching distillation: DMD and DMD2 (Yin et al. 2024)
- One-step flow methods: shortcut models (Frans et al. 2024) and MeanFlow (Geng et al. 2025)
- Exercise: distill your 7.3 model to 1–4 steps two ways (reflow, then consistency), and compare quality against steps.

**7.7 Evaluation (ongoing).** Learn how each metric works and how it fails before you trust a result:
- FID (the distance between Gaussians fitted to Inception features of real and generated images);
- CLIP score (how well an image matches its text prompt);
- FVD and VBench for video;
- learned preference scorers;
- human preference studies with confidence intervals.

**Done with Stage 7 when:** you can read a paper or company post on fast video generation and say, claim by claim, what was compared against what and whether the evidence supports it.
Courses that cover most of this stage: Stanford CS236 (*Deep Generative Models*, notes are public) and MIT 6.S184.

### Stage 7 capstone: train your own text-to-image model (3–4 weeks)

Type a sentence, get a picture, from a diffusion transformer you wrote and trained on your own 5090.
Based on DiffSynth-Studio's [*Train from scratch*](https://diffsynth-studio-doc.readthedocs.io/en/latest/Research_Tutorial/train_from_scratch.html) tutorial, which trains a 1B-parameter model on 1M images in 5 days on the equivalent of 8 A100s. You build a smaller one.
Do steps 1–6 after 7.4, and step 7 after 7.6.

**Write yourself:** the DiT, the noising and loss, the training loop, the sampler, and the evaluation.
**Reuse, frozen:** the text encoder and VAE of [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) (Apache 2.0).
**Leave until step 4:** [their code](https://github.com/modelscope/DiffSynth-Studio/tree/main/examples/train_from_scratch). It is short and contains the answers.

| | Theirs | Yours |
|---|---|---|
| Model | 20 blocks, width 2048, 1B parameters | 12–16 blocks, width 1024, about 165–220M |
| Images | 1M, generated by another model, not released | 200–500k from [text-to-image-2M](https://huggingface.co/datasets/jackyhate/text-to-image-2M) (2M captioned images at 512 px; mostly generated too) |
| Resolution | 128 → 256 → 512 px | 128 → 256 px |

1. **Cache the data.** Run every image through the VAE and every caption through the text encoder once, and save the results.
   - Work out the disk space first. A 256 px image becomes 256 tokens of 128 numbers; each caption token is 2,560 numbers. Which one fills the disk?
   - Hold out 5,000 image-caption pairs that you never train on.
   - **Done when:** you can decode a cached latent back into the right picture.
2. **Overfit 100 images.** Most bugs show up here, in about an hour instead of a week.
   - **Done when:** the training captions give back recognizable versions of their images.
3. **Train at 128 px, then continue at 256 px.**
   - Time 100 steps first and work out how long the full run will take. Then choose the model size and image count to fit about a week.
   - For reference, a quick test on the 5090 (random data, no `torch.compile`, batch 32, 128 caption tokens) trained the 12-block model at about 690 images/s at 128 px and 360 at 256 px, and the 16-block model at about 480 and 230. Reading the cached data from disk may be slower than that, so check it separately.
   - Log the loss on the held-out pairs, and sample the same 16 prompts every few thousand steps.
   - **Done when:** the pictures match simple prompts, such as "an orange cat on a desk", that are not in the training set.
4. **Compare with their code.** Find every difference and decide which version is better. Look closely at:
   - how the noise level is sampled during training;
   - what number format the weights are stored in, and what that does to a tiny optimizer step;
   - what classifier-free guidance needs from training, and whether their loop provides it;
   - what is missing that 7.2–7.4 taught you to include.
5. **Run one controlled experiment.** Their model has no adaLN: the noise level enters only as an extra RoPE coordinate on the image tokens. Train two small models that differ only in this (RoPE against adaLN-Zero), with the same data, steps and seeds.
   - Write down your prediction before you start.
   - **Done when:** you can say which is better, by how much, and whether the gap is bigger than the gap between two seeds.
6. **Evaluate.** Compute FID and CLIP score on the held-out captions, at several guidance scales. Plot one against the other and explain the shape.
7. **Distill to 4 steps.** Use one method from 7.6 on your own model. Compare 50 steps against 4 on speed, FID, CLIP score, and a blind side-by-side test where someone else picks the better image.

**Done with the capstone when:** you have a one-page write-up with sample grids (not only the best ones), the experiment, the 50-step against 4-step comparison, and what you would change next.
**Optional:** rent 8 GPUs and train the 1B version, once the small one works end to end.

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

Full-time, Stages 1–6 take about 3 months, and Stage 7 adds about 2 more, plus about a month for its capstone. Stages 1–3 are the core. After those, papers and new architectures are much easier to follow. My knowledge goes up to mid-2026, so check modded-nanogpt and recent model reports for anything newer when you get to Stage 3.
