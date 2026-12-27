# Learning Transformers

**[Open the study guide](STUDY.md)** or go straight to [the first notebook](stage1/01_autograd.ipynb).

Imagine a model has just read `Sp`. Which letter should it predict? What would have to change inside the model for `e` to become more likely? The first two stages take you from the derivative of one number to a Transformer that can answer that question in context.

From there you have two routes. You can keep working with text, or use the same attention mechanism to turn noise into an image. The shared prerequisite is [the small Shakespeare GPT](stage2/04_gpt_from_scratch.ipynb).

## Choose a route

| Stage | First question | Where it leads |
|---|---|---|
| [1 · Backpropagation](stage1/01_autograd.ipynb) | If I nudge one weight, which losses move? | [Train a names model with your own derivatives](stage1/05_backpropagation.ipynb) |
| [2 · GPT](stage2/01_bpe_tokenizer.ipynb) | How much text has the model already seen when it answers? | [Train and sample a character model](stage2/04_gpt_from_scratch.ipynb) |
| [3 · Diffusion Transformers](stage3/01_from_noise_to_data.ipynb) | How can a deterministic rule turn a cloud of points into two ink dots? | [Generate a requested digit in a learned code space](stage3/07_latent_diffusion.ipynb) |
| [7 · Images and video](stage7/README.md) | Which details can survive compression? | [Write a small text-to-image generator and compare samplers](stage7/08_text_to_image.ipynb) |
| [3L · Modern language models](stage3l/README.md) | When should a faster Transformer give exactly the same logits? | [Train a decoder and measure the effect of each change](stage3l/06_training_a_decoder.ipynb) |
| [4 · Scaling](stage4/README.md) | How much of a fixed budget should go into model size? | [Make a forecast before revealing the last experiment](stage4/03_extrapolation.ipynb) |
| [5 · Post-training](stage5/README.md) | What counts as getting a customer’s request right? | [Compare supervision, preferences and rewards](stage5/05_group_rewards.ipynb) |
| [6 · Inference, experts and interpretation](stage6/README.md) | How much work does one answer cost? | [Serve a batch](stage6/02_serving.ipynb), [route tokens](stage6/05_mixture_of_experts.ipynb) or [intervene on a feature](stage6/06_sparse_autoencoders.ipynb) |

**If you came for DiTs**, follow 1 → 2 → 3 → 7. **For language models**, follow 1 → 2 → 3L. Then choose 4, 5 or a branch of 6. The `L` stands for language. Neither route depends on finishing the other one.

## Try a result before the derivation

Run `uv sync` and `uv run jupyter lab` at the repository root. In the [text-to-image notebook](stage7/08_text_to_image.ipynb), run the first code cell. It compares three captions with identical starting noise. Change one word and predict which part of the picture will change. The included weights draw two coloured shapes arranged left and right. This deliberately small world lets us tell **exactly which part of a request** went wrong.

If you prefer text, open [cached decoding](stage3l/03_cached_decoding.ipynb). Work out which keys the second new token may read after a three-token prefix. A plausible continuation can hide a broken mask. Comparing each logit exposes it.

For a real post-training puzzle, [ask a pretrained model for tickets](stage5/06_open_model.ipynb). It preferred the right wording in 33 out of 33 comparisons. How many right answers would you expect it to give when it has to write the reply itself?

The [study guide](STUDY.md) describes the exercise format, datasets and checkpoints. From Stage 3 onward the default worksheets run on CPU with the included measurements and figures. Training runs are separate. The [measurement log](labs/results/README.md) records the data splits, seeds, units, checkpoints and commands behind the figures.

## Where the lessons come from

Read the relevant source **after** an attempt. Take one equation or a short piece of code and translate it into the notebook's notation. The questions below make useful reading tests.

| Source | A question to take to it |
|---|---|
| [Karpathy’s Zero to Hero](https://karpathy.ai/zero-to-hero.html) and [makemore](https://github.com/karpathy/makemore) | Where do the gradients from two uses of the same embedding meet? |
| [Build nanoGPT](https://github.com/karpathy/build-nanogpt) and [Raschka’s LLMs from scratch](https://github.com/rasbt/LLMs-from-scratch) | Which index in the target corresponds to each output row? |
| [Stanford CS336](https://cs336.stanford.edu/spring2025/) | Would you still prefer a larger model if you had to pay for every token? Try the [data assignment](https://github.com/stanford-cs336/assignment4-data) before scaling up. |
| [MIT’s diffusion and flow matching course](https://diffusion.csail.mit.edu/2026/) and [Stanford CS236](https://cs236.stanford.edu/) | Which endpoint is noise? Which quantity is predictable under squared error? |
| [DiT](https://arxiv.org/abs/2212.09748), [joint text–image Transformers](https://arxiv.org/abs/2403.03206) and [DiffSynth’s training tutorial](https://diffsynth-studio-doc.readthedocs.io/en/latest/Research_Tutorial/train_from_scratch.html) | Where can the clock, class or caption change a patch update? |

The notebooks include short derivations, worked examples and direct links to the relevant papers or implementations. No video is required.

<a id="advanced-generation"></a>
## The image capstone

Start with [the nine lessons](stage7/README.md). Keep the denoising clock separate from the frame number in a video. In the [small capstone](stage7/08_text_to_image.ipynb) you implement the joint Transformer block, velocity predictor, training objective, optimiser step and sampler. The scene renderer and trained checkpoint are supplied. A held-out object pair gives a precise test of whether the model can combine two familiar ideas in an unfamiliar way.

For the [larger version](stage7/LARGE.md), reuse the frozen image and text encoders from FLUX.2-klein. First check that a cached example decodes to the right picture. Learn 100 examples. Time the data path before attempting a longer 128 → 256 pixel run. Finish with a controlled intervention on how the model reads time and compare 50 steps, four steps and a four-step student.

## Larger experiments for your GPU

1. **Language modelling.** [Profile a 124M-parameter GPT](stage3l/README.md#larger-run), check restart equivalence and plan a FineWeb-Edu run of about ten billion tokens. Compare HellaSwag scoring rules. For a speed study, use [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) and write down the hardware, data, target and timing boundaries before comparing runs.
2. **Post-training.** Carry the evaluation protocol from the [ticket example](stage5/README.md) to a local open model. Compare full updates and low-rank adapters under identical decoding rules. Keep a final test set aside.
3. **Systems.** Check [a fused normalisation kernel](stage6/04_fused_kernels.ipynb) against PyTorch before timing it. Compare how much data each implementation moves. Run the [two-worker demonstration](stage6/07_parallel_training.ipynb) to see what changes when the examples are split unevenly.
4. **Images and video.** [Profile the frozen encoders, overfit 100 pairs and transfer to a larger resolution](stage7/LARGE.md). [Trace a video sampler](stage7/README.md#video-lab). Then write a one-page comparison with fixed prompts, costs, uncertainty and consecutive sample grids.

These are optional projects. Check the installed Torch build and the device it sees, then time a small pilot with real input files. Use your measurements to budget a longer run. Keep your own results in [runs.md](runs.md).

## Printing and checking your work

The [study guide](STUDY.md) is the lesson index. The [print guide](tools/README.md) explains how to make local A4 workbooks with linked hints and solutions, and how to run the notebook checks on copies. The original [Stage 1 recap sheets](docs/notes/README.md) keep the early questions and mistakes alongside the worked examples.
