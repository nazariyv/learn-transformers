# How to study

**New here?** Start with [one scalar derivative](stage1/01_autograd.ipynb). **Already built the small GPT?** Choose the next thing you want to make.

* For a requested image, follow [3 · Diffusion Transformers](#stage-3) → [7 · Images and video](#stage-7).
* For a language model, start with [3L · Modern language models](#stage-3l). Then choose [4 · Scaling](#stage-4), [5 · Post-training](#stage-5) or [6 · Inference, experts and interpretation](#stage-6).

Both routes begin with [Stages 1 and 2](#the-path). Each new lesson explains the idea next to the code. You can work through the notebooks without watching a lecture.

## Start

```bash
uv sync               # once
uv run jupyter lab    # opens in your browser
```

Open [01 · Autograd](stage1/01_autograd.ipynb) and use Shift+Enter to run one cell at a time.
You can also open the notebooks in VS Code (pick the `.venv` Python as the kernel).

The earlier names and Shakespeare experiments cache their datasets on first use. The first comparison with GPT-2's tokenizer may download its vocabulary. Once the project environment is installed, the default Stage 3, 3L and 4–7 worksheets work offline.

## How each notebook works

- In **Stage 1, 01–04**, some cells may already hold your answers. In a fresh exercise replace `raise NotImplementedError`, then run the check below it. Use the **Hint** if you get stuck. The file `stage1/checks.py` contains the answers.
- In **Stage 1, 05**, start on paper. Make a prediction and write down why before opening the worked reasoning. For coding exercises, replace `None` and run the check. **Open** means the exercise is waiting for an answer. **Agrees** means the numbers match.
- In **Stage 2**, predict what should change when you edit one letter. Write down why, then run the experiment. Replace the lines beginning `raise NotImplementedError` and rerun the definition and its check. **Open** marks an unfinished exercise. Each exercise has a **Hint** and a separate **Worked solution**.
- In **Stage 3**, [start with two ink dots](stage3/01_from_noise_to_data.ipynb). Make the first prediction on paper. Each exercise has a check, a hint and a worked solution. You can learn from the embedded figures with training switched off.
- In **Stages 3L and 4–7**, start each lesson with a fresh kernel. Run the setup even if you're only doing one exercise. Read **Open** as a prompt to try it. After **Agrees**, explain why the answer had to have those values. The longer training runs start switched off.

**A way to avoid guessing shapes.** Name one input and one output entry. Hold everything else fixed. If the input changes, which outputs can change with it? If you see a mean, duplicate one example and predict whether its contribution or the whole answer should change. Now write the tensor expression. After the check, try a different batch size or swap two inputs and predict again.

## The path

| # | Notebook | You build | Time |
|---|----------|-----------|------|
| 1 | [01 · Autograd](stage1/01_autograd.ipynb) | an autograd engine + a tiny neural net | 3–5 h |
| 2 | [02 · Bigram](stage1/02_bigram.ipynb) | first language model: counting, then neural | 2–3 h |
| 3 | [03 · MLP](stage1/03_mlp.ipynb) | an MLP language model with embeddings | 3–4 h |
| 4 | [04 · Diagnostics](stage1/04_diagnostics.ipynb) | plots that explain why training breaks | 3–4 h |
| 5 | [05 · Backpropagation by hand](stage1/05_backpropagation.ipynb) | work out one update for `emma` and `ella`, then train the names model with your own gradients | 3–5 h |
| 6 | [01 · Byte Pair Encoding](stage2/01_bpe_tokenizer.ipynb) | Learn pieces from text, use the rules on unseen passages and recover the original bytes | 2–3 h |
| 7 | [02 · Self-attention](stage2/02_self_attention.ipynb) | Work out one row of attention, hide future tokens and combine several heads | 3–4 h |
| 8 | [03 · Transformer block](stage2/03_transformer_block.ipynb) | Give tokens a position, normalise their features and add attention and feed-forward updates | 3–4 h |
| 9 | [04 · GPT from scratch](stage2/04_gpt_from_scratch.ipynb) | Predict each next character, fit one batch, train on Shakespeare and sample new text | 3–5 h |

**One question to keep for later.** A validation row can contain a name that's also in training. The original split has 424 shared spellings. [Stage 4, Lesson 05](stage4/05_data_mixtures.ipynb) shows how to reserve whole spellings when you want to test generalisation to unfamiliar names. Keep the original row split for comparisons within Stage 1.

**Stage 1, 05 is the complete backpropagation lesson.** Sections 1–2 work through the two names by hand. Section 3 repeats the calculation in PyTorch and is a good place to pause. Section 4 builds the full model. Section 5 extends the same reasoning to LayerNorm and BatchNorm. Only the optional training experiment needs the full names dataset.

<details><summary>Earlier versions and saved work</summary>

The original [05](stage1/05_backprop_ninja.ipynb), [05b](stage1/05b_backprop_clean.ipynb), [05c](stage1/05c_backprop_by_prediction.ipynb) and [05c worksheet](docs/notes/05c-backprop-worksheet.pdf) are here if you want to revisit your notes. You can go straight from the new 05 to Stage 2.

</details>

## A way to check your understanding of Stage 2

Try these questions with the code hidden. Each one leads into the next notebook.

1. After learning a token for `peak`, why might the first two IDs of `Speak` reveal more than the prompt `Sp`?
2. At the `p` in `Speak`, how can the input `e` have zero attention weight while the answer `e` has high probability?
3. Why can the last row of one attention layer give the same result for `pea` and `epa`? What can break that symmetry?
4. How could you show that a trained GPT uses the earlier letters without generating any text?

Each notebook runs in a fresh kernel. [gpt_layers.py](stage2/gpt_layers.py) supplies completed versions of earlier layers for 03 and 04. In 04, the training cell runs the 900-step preset once Exercises 4.1–4.4 pass. The two sampling exercises can be checked separately before training.

<a id="stage-3"></a>
## Stage 3 · From noise to a requested digit

Start here once you've built the Stage 2 Transformer block and followed the Shakespeare training loop. You can leave the larger GPT-2 reproduction and the [modern language model track](#stage-3l) for later.

| Lesson | Question to answer before moving on |
|---|---|
| [01 · From noise to data](stage3/01_from_noise_to_data.ipynb) | Why does getting the average right still put every ink drop in the wrong place? |
| [02 · Flow matching](stage3/02_flow_matching.ipynb) | How can we learn a velocity when the training arrows disagree? |
| [03 · Diffusion and denoising](stage3/03_diffusion_and_denoising.ipynb) | If the denoiser is exact, why can one step still fail? |
| [04 · Images as tokens](stage3/04_images_as_tokens.ipynb) | Which pixels belong to a patch, and why can it see all the others? |
| [05 · Diffusion Transformer](stage3/05_diffusion_transformer.ipynb) | Why can the readout learn while attention still has zero gradient? |
| [06 · Conditional generation](stage3/06_conditional_generation.ipynb) | What changes if we ask for a seven but keep the starting noise fixed? |
| [07 · Latent diffusion](stage3/07_latent_diffusion.ipynb) | Why can a decoder reconstruct real images yet fail on random codes? |

**Three natural stopping points.** After 03 you can explain how to generate a distribution. After 05 you have a working image model. After 07 you can draw the complete route from noise to a requested digit in a learned code space.

Each lesson starts in a fresh kernel. Replace the `raise NotImplementedError` line and run the definition and its check again. **Open** marks a missing answer. **Agrees** means the exercise passed. The [shared layers](stage3/dit_layers.py) let you start a new lesson without copying previous solutions. The estimates in the notebooks use one clock throughout, from noise at time 0 to data at time 1.

**Running the experiments.** The default worksheets need no download after setup. The tiny CPU experiments run as you solve the exercises. A small trained model is included so you can generate digits in 07 without a training run. For the longer MNIST experiments, see [the run guide and reference results](stage3/README.md). When making a PDF, expand the explanations or worked solutions you want to keep. The figures are stored in each notebook.

<a id="stage-7"></a>
## Stage 7 · Images and video

You can start [Stage 7](stage7/README.md) here. Keep the Stage 3 clock. When you read a paper, label its two endpoints first. Carry this test through the stage. **If I change one word, can I predict which pixels should move?**

| Lessons | What to work out |
|---|---|
| [01 · Compression](stage7/01_compression.ipynb) | Can the best reconstructions come from the worst generator? |
| [02 · Image diffusion](stage7/02_image_diffusion.ipynb) → [03 · Continuous time](stage7/03_continuous_time.ipynb) | Take two different steps from the same noisy image. Which parts of the resulting distributions agree? |
| [04 · Text and patches](stage7/04_caption_attention.ipynb) → [05 · Video](stage7/05_video.ipynb) | Change `left` to `right`. Which attention scores can change? What does time mean for a noisy video? |
| [06 · Fewer steps](stage7/06_distillation.ipynb) → [07 · Evaluation](stage7/07_evaluation.ipynb) | What is the fairest baseline for a fast generator? Can a metric recognise a correct picture delivered to the wrong request? |
| [08 · Text to image](stage7/08_text_to_image.ipynb) → [09 · Frozen encoders](stage7/09_frozen_encoders.ipynb) | Build the small model, choose a sampler and estimate the cost of a larger run. |

**A short first session.** Run the first code cell in 08. Keep the seed fixed and swap just the first shape. On paper, draw two pictures that would both satisfy the edited request. Ask why pixel error against one of them might penalise the other. This question comes back in 07.

**Finish with a decision.** In 08 stop before the test table and decide what would justify training a second model. After seeing the data, write a paragraph defending your choice. Then read the [sample report](stage7/REPORT.md). The [larger image project](stage7/LARGE.md) is optional.

<a id="stage-3l"></a>
## Stage 3L · Modern language models

Start after Stage 2. The image lessons are independent. For each change, decide **before** comparing losses whether it ought to preserve the exact prediction of the old network.

| Lessons | A question to settle |
|---|---|
| [01 · Residual stream](stage3l/01_residual_stream.ipynb) → [02 · Rotary attention](stage3l/02_rotary_attention.ipynb) | Which operations see an absolute position, a relative position or neither? |
| [03 · Cached decoding](stage3l/03_cached_decoding.ipynb) → [04 · Efficient attention](stage3l/04_efficient_attention.ipynb) | Why should splitting a prefix or splitting a sum preserve the logits? |
| [05 · Optimisation](stage3l/05_optimisation.ipynb) → [06 · Train a decoder](stage3l/06_training_a_decoder.ipynb) | Would the same amount of training mean the same number of tokens, updates or seconds? |

Draw a single attention row by hand before trying the cache check. For each position write the **absolute** index and circle the keys it may read. If the code fails, compare the circles before inspecting tensor shapes. For a substantial run use [the 124M pilot](stage3l/README.md#larger-run).

<a id="stage-4"></a>
## Stage 4 · Spend a training budget

1. [Measure a run](stage4/01_measuring_scale.ipynb). Keep the corpus and scoring rule fixed.
2. [Allocate compute](stage4/02_compute_optimal.ipynb). Derive an optimum and check whether the first set of observations actually brackets it.
3. [Make a forecast](stage4/03_extrapolation.ipynb). Write down your prediction before revealing the largest budget.
4. [Transfer a learning rate](stage4/04_width_transfer.ipynb). Measure what one step does to a feature when you change width.
5. [Mix training data](stage4/05_data_mixtures.ipynb). Choose between the names and Shakespeare corpora without changing the number of training targets.

**Checkpoint.** If the best model is at the very edge of your grid, what run would you buy next? See [the reproduction notes](stage4/README.md) for changing the budget from operations to wall time.

<a id="stage-5"></a>
## Stage 5 · Teach a model to answer a request

Begin with [01 · Evaluation](stage5/01_evaluation.ipynb) and [02 · Supervised fine-tuning](stage5/02_supervised_finetuning.ipynb). A theatre customer asks how many tickets they will get. The model can speak fluently, format the answer correctly and still get the count wrong. Keep those scores separate.

* [03 · Low-rank adaptation](stage5/03_low_rank_adaptation.ipynb) asks how far we can get by training only a small correction to a matrix.
* [04 · Preference learning](stage5/04_preference_learning.ipynb) asks which of two replies gained probability relative to a frozen model.
* [05 · Group rewards](stage5/05_group_rewards.ipynb) asks what the update learns if all the answers are equally wrong.
* [06 · A pretrained model](stage5/06_open_model.ipynb) asks how the same model can succeed at every comparison and fail on every free reply. The 18 runs are included.

**Checkpoint.** Choose a metric and a decoding rule. Explain which of them could change the measured accuracy with every model weight frozen. Only then use [the final test](stage5/README.md#final-test).

<a id="stage-6"></a>
## Stage 6 · Choose a branch

After Stage 3L, follow one row or all four. Each lesson supplies the inputs it needs.

| Branch | Lessons | Test of understanding |
|---|---|---|
| Serving | [01 · Quantisation](stage6/01_quantisation.ipynb) → [02 · Batching](stage6/02_serving.ipynb) → [03 · Speculative decoding](stage6/03_speculative_decoding.ipynb) → [04 · Fused kernels](stage6/04_fused_kernels.ipynb) | Can an exact sampler and a smaller representation change different parts of the cost? Which can change the distribution? |
| Experts | [05 · Mixture of experts](stage6/05_mixture_of_experts.ipynb) | If every expert gets almost the same number of assignments, what have you learned about prediction quality? |
| Interpretation | [06 · Sparse autoencoders](stage6/06_sparse_autoencoders.ipynb) | When does a feature fire? What happens to one particular logit if you remove its contribution? |
| Parallel training | [07 · Two workers](stage6/07_parallel_training.ipynb) | Which denominator makes an update match the one on a single device with unequal reply lengths? |

Use [the systems guide](stage6/README.md) for the optional Triton lab. Record hardware, batch size, sequence length and timing boundaries.

## Print and revisit

Use [the workbook instructions](tools/README.md) for A4 copies. The first four Stage 1 lessons have [recap sheets](docs/notes/README.md) with earlier questions. For the later exercises, keep the hints and worked solutions at the back. On a second pass, hide the code and explain one line from its effect on one example.

For each experiment, add one line to [runs.md](runs.md). Record the change, the baseline, your prediction, the result and one possible confounder. For the included experiments, use [the measurement log](labs/results/README.md).

The optional `./day1/run.sh small` experiment trains Karpathy's nanoGPT on Shakespeare. The [saved log](day1/train_small.log) and [sample](day1/sample_small.txt) let you inspect that baseline without a new run.
