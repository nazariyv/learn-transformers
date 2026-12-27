# Reproducing the measurements

Numbers here are outcomes of small CPU experiments, included so the notebooks work offline. The commands use a fresh output location and never overwrite the original evidence. Run from the repository root with the project environment active. Torch operations use float32 and one CPU thread for the small language training runs. The open-model experiment uses eight. Timing is elapsed time on a shared machine. It varies with load, including other runs executing concurrently.

## Character models

Use Stage 2's `load_shakespeare()` once for training. The reference file has 1,115,394 characters, alphabet size 65 and SHA-256 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`. The first 1,003,854 characters supply training windows. The suffix supplies 256 fixed validation windows (sampling seed 405). All are drawn with replacement. Each row predicts the next character. The validation metric is mean negative log probability in nats per target.

[Decoder](../decoder.py) and [experiments](../runs.py) use two blocks, four attention heads, no dropout and context capacity 128. Training uses 12 windows of 64 targets per update, global norm clipping at 1, AdamW peak 0.003, betas 0.9 and 0.95 and decay 0.1 on matrices. Initialisation seeds are 11, 37, 71 and 101. Window sampling uses the seed plus one. Each run starts fresh. `n` counts per-token dense matrix entries, `params` all learned entries, `tokens` all scored training targets, `flops` the estimate `6 * n * tokens`, `seconds` cumulative training time excluding validation, `train` the last minibatch's pre-update loss, `val` the post-update validation loss and `grad` the pre-clipping gradient norm.

| Evidence | Design | Reproduce |
|---|---|---|
| `ablation.csv` | 7 cumulative designs × 4 seeds × 10 checkpoints. The last design of seed 11 at 500 updates is `theatre.npz`. | `python -m labs.runs ablation` |
| `optim.csv` | 2 optimisers × 2 schedules × 4 seeds × 10 checkpoints. The AdamW cosine cell repeats the last ablation design. The Muon variant uses a 0.02 matrix peak. | `python -m labs.runs optim` |
| `scale.csv` | 8 widths × 5 budgets × 4 seeds. Costs are nominal billions of matrix FLOPs rounded to whole updates. The original widths 24–128 were extended to include 8 and 16. The fifth budget is reserved for forecasting. | `python -m labs.runs scale` |
| `width.csv` | 2 parameterisations × 3 widths × 6 rates × 4 seeds. Four-character MLP contexts, 128 examples per step. `motion` is the RMS pre-activation change after the first step. `val` scores 2,048 validation windows after 180 steps. | `python -m labs.scaling` |

The corresponding results of the two AdamW cosine runs agree up to recorded precision. Timing varies. Width 32 in the [width-transfer experiment](../scaling.py) is the base setting shared by the two parameterisations. Treat these duplicate controls as checks, not additional independent seeds.

### Data mixtures

[mixtures.csv](mixtures.csv) was generated with `python -m labs.mixtures`. Use `load_words()` from Stage 1 and `load_shakespeare()` from Stage 2 once before retraining. The names file has SHA-256 `0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d`. The [mixture experiment](../mixtures.py) repeats the original seed-42 row split, reserves test spellings first, then development spellings, and retains one training entry for each remaining name. We sorted the retained spellings, shuffled with seed 2026 and appended a newline after each name. This gives 166,573 training characters and 22,065 development characters.

Each experiment uses a width-32 modern decoder, 500 AdamW updates, the cosine schedule and the same 65-character vocabulary. Of the 12 sequences per update, `name_rows` come from names and the rest from plays. For a paired comparison, we generate all 12 candidates from each source at every step, irrespective of which ones we select. Validation uses 256 fixed windows of 64 targets for each source. Sampling seeds are 406 for names and 405 for plays. Each column gives mean nats per character. Repeat the experiment before attributing a small change to the data mixture.

## Box office

`python -m labs.boxoffice` regenerates the [synthetic task](../boxoffice.py) and all its model files. The 136 unordered input pairs are shuffled with seed 43. The 100 training groups expand into 188 prompts and the 18 development groups into 33. The 18 test groups remain unused in the figures. Counts in the logs are rates over requests. `ok` means a valid reply with a correct count, `valid` either accepted grammar, `direct` the requested grammar and `exact` a direct correct reply.

* `lookup.csv` records the ordinary embedding control. We inspected development failures and explored alternative input features before using the learned number line. Architecture choice is informed by the development set.
* `ledger.csv` and `tickets_base.npz` use the ordered embeddings and 600 updates on ledger records. `loss` is the last training batch's next-token loss. The generated-reply metrics are measured on the clerk format, unseen during this phase.
* `sft.csv` starts four independent variants from that checkpoint. The 120th direct and mixed-style updates are `tickets_sft.npz` and `tickets_mixed.npz`. Adapter initialisation uses seed 14. All runs use 32 examples per batch. Model initialisation uses seed 16 and the supervised sampler seed 21.
* `dpo.csv` starts from the mixed-style checkpoint and records greedy development rates plus mean given-answer log probabilities and the reference-adjusted log odds.
* `policy.csv` starts three runs from the same direct SFT checkpoint. Each rollout batch uses 32 prompts × 8 draws. `active` is the fraction of groups with mixed rewards in the latest batch, set to zero at the initial untrained step. `train` and `dev` are the exact probabilities of sampling the correct count, averaged over the respective prompts. `greedy` scores the most probable count on development prompts. The output is constrained to numbers.

All supplied `.npz` files contain numeric arrays. Loading uses `allow_pickle=False`. No private examples or external model weights are needed.

### Open model

[open_model.csv](open_model.csv) records 18 runs of [the optional lab](../../stage5/README.md#optional-open-model-lab). We used the base [Qwen2.5-0.5B checkpoint and tokenizer](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987), Transformers 5.20.2, PyTorch 2.15.0 and eight CPU threads. The model ran in float32. We used the same 188 training prompts and 33 development prompts as the ticket experiment, rendered as Guest/Clerk dialogues. No test prompts were used in the grid.

* `rank=0` updates all model parameters. `rank=8` trains query and value adapters with scale 2. Each run starts fresh. Batch size is two, seed is 19, 41 or 73 and the learning rate is constant for 20 AdamW updates. Each run scores only the completion, including the stop token. Each step averages the negative log probabilities of the scored tokens in that step. Gradient norm is clipped at 1. Training prompts are drawn with replacement. The adapter and full model see the same batches for a matching seed.
* `stopped`, `formatted` and `exact` are counts out of `requests`. The [runner](../open_chat.py) generates greedily with a twelve-token limit and requires the end marker. It reports these counts divided by the request count in `experiment.json`. Strip outer whitespace, require a sequence of ASCII digits, one space and `tickets` for format, and require the exact decimal count for correctness.
* `prefer` counts prompts on which the supplied direct answer has greater summed log probability than the supplied answer starting with `total`. Both contain the correct sum. `margin` is the mean log-probability difference in nats. `nll` is the negative log probability per token of the provided direct answers averaged over `targets`. All 18 initial evaluations agreed. There were 33 preferences for the direct form, mean margin 3.33381, mean negative log probability 3.10776 over 158 answer tokens and zero stopped replies.
* [open_follow_up.json](open_follow_up.json) records two separate continuations of the full update at rate 0.00002 and seed 19. We used rank 8 and rate 0.00003, with five DPO updates or ten group-reward updates. Both use seed 19. The latter samples eight actions per group and asks for the last digit only. Its reward is the mean of the probability assigned to the correct digit, conditional on choosing among the ten digits. The evaluation still uses the same 33 prompts with the changed instruction. These short runs illustrate differences between metrics.

These are development experiments. In particular, the two original learning rates were tried before the full grid. The extended comparison was motivated by that observation. The test groups remain available for a separately chosen protocol.

## Inference, experts and interpretation

* `python -m labs.inference` produces `quant.csv`, `draft.csv` and `bigram.npz`. The 16,384 validation targets are the same as in Stage 3L. `bytes` includes packed weights, full-precision scales, padding and uncompressed parameters. `relative_rmse` is the Euclidean norm of the dense-weight errors divided by the norm of those original weights. `changed` measures argmax disagreement. The proposal model is an add-one-smoothed bigram on training text. Each draft trial verifies one block after the first 16 characters of a validation window. Its seed is 77 plus the zero-based window index.
* `python -m labs.experts` trains the final-block top-two MoE with four experts. `experts.csv` contains six 300-update runs (seeds 17, 31 and 79, penalties 0 and 0.1). `peak` is the largest assignment share across four experts on 64 fixed validation windows. Each token creates two assignments. There is no dropping in these runs.
* `python -m labs.features` trains `dictionary.npz` on residuals immediately before final normalisation. `dictionary.csv` reports the fraction of squared variation explained relative to the training mean, number of dictionary entries used and active coordinates per row. `intervention.csv` contains the training-selected feature, mean activation, original and edited newline probabilities and sixteen controls with matched subtraction length. The reported positions come from 128 validation windows, which may overlap. No inference throughput or general causal interpretation follows from these tables.

## Images and video

All the recorded training below ran on the CPU in float32 with two Torch threads. Times exclude validation unless stated and describe this machine only. Numeric weights are from these teaching runs. Training commands save new runs in `out/`. The notebooks and evaluation commands read the fixed references in this folder, so running a new experiment cannot silently change a comparison.

### Compression and pixel models

The training data for the [VAE study](../compression.py) are the first 16,000 examples of the 55,000 training digits in Stage 3. Use the same [MNIST archive and validation split](../../stage3/README.md). The 5,000 held-out training digits provide validation data. The official test images remain unused. `reader.npz` comes from 800 updates, seed 81, and scores 96.8% on those 5,000 real validation digits. It is a small classifier with one hidden layer.

```sh
python -m labs.compression --setting reader
python -m labs.compression --setting all
python -m labs.images noise --steps 4000
python -m labs.images flow --steps 4000
python -m labs.images noise --dataset cifar --steps 3500
python -m labs.sampling
python -m labs.sampling --keep-original-noise --out out/original_noise
```

* `compression.csv` joins the five one-row files in `SETTINGS` order. Each row uses 900 VAE updates (initialisation 27) and 1,200 conditional DiT updates (initialisation 31), both at batch 32. `reconstruction` and `stochastic` measure pixel MSE on the same first 128 validation images. `kl` is a mean per image. `val_velocity` is the final field loss on standardised codes. `requested` uses 200 generated examples, 24 Euler steps and guidance 1.75. The different grids use different noise dimensions. Training, cache and field times are separate. `compression_repeat.csv` comes from the optional longer run in 01, also available via `python -m labs.compression --setting fine --field-steps 2400 --out out/fine_long`.
* `digit_noise` and `digit_flow` each use the full MNIST training partition. `colour_noise` uses the first 45,000 items from the five training batches of the [CIFAR-10 binary archive](https://www.cs.toronto.edu/~kriz/cifar.html), reserving 5,000 for validation. Each stem identifies a training trace and the final moving-average weights. Seed 43 initialises the U-Net. The training generator uses 44, the fixed validation generator 45. Resume an interrupted run with the same arguments. A `--stop-at` checkpoint preserves the original learning-rate horizon.
* `sampling.csv` uses matched starts from seed 707 and 20 draws per digit. DDPM draws fresh noise with seed 103. `evaluations` includes the two guidance calls when both are needed, and both slopes for Heun. `spread` is the population variance of clipped pixels within a digit, averaged over pixels and digits. `sampling_original.csv` repeats the comparison with the pre-clipping noise estimate. The velocity rows coincide by construction. [Sampling code](../sampling.py) also saves unselected gallery rows including the CIFAR examples.

### Motion and distillation

```sh
python -m labs.video
python -m labs.video --steps 10000 --out out/motion_long
python -m labs.distill paths
python -m labs.distill teacher
python -m labs.distill reflow
python -m labs.distill consistency
```

* `motion` and `motion_long` are separate 3,000 and 10,000 update runs. Each [motion model](../video.py) sees the same 4,096 training clips and 512 validation clips, with model seed 932. Training uses conditional flow matching from Stage 3. Evaluation uses 200 starts (seed 555), 20 Euler steps and guidance 1. The shared-start demonstrations use just one initial noise tensor across all four directions. The two runs scored 195 and 200 correct directions and 5.42 and 7.44 pixels mean signed travel out of eight.
* The [distillation path cache](../distill.py) takes about 208 MiB. It contains 4,096 trajectories (seed 109), each with 17 states from 16 Euler steps at guidance 1.5. Each student starts from `digit_flow.npz` and uses seed 117 for 1,500 updates. `digit_reflow.npz` and `digit_consistency.npz` are their moving-average weights. `distillation.csv` concatenates `teacher.csv`, `reflow.csv` and `consistency.csv` in that order. Timing is a single CPU measurement on 200 shared starts (seed 15) before invoking the reader.

### Captions

**Can the model reproduce its training pictures?** Run `python -m labs.memorisation` for the separate 100-scene test in Lesson 08. This writes `out/memorisation.csv`. The joint model uses seed 42 and 2,500 updates on the first 100 training requests with one rendering each (seed 51). Every 250 updates we evaluate the averaged model in three ways.

* `seen` uses 76 of the original training scenes, selected once without replacement using seed 666.
* `redrawn` keeps those captions in order and redraws their offsets and sizes with seed 52.
* `held` uses two renderings per development request, seed 72. All 38 requests describe object pairs absent from training.

Each column is the mean squared error of the predicted velocity across four draws of noise and time per example. Replay the same draws from seed 144 for every column and checkpoint. The first draw for `held` is the regular validation calculation in `canvas.fit`. The curve measures generalisation in velocity prediction. Sample quality is a separate experiment.

**What if we use all 2,472 training scenes?**

Run the following in a shell from the repository root. These are twelve independent training runs, followed by a teacher-pair cache, student fitting and evaluation. Run only the last command to use the supplied teacher and student directly.

```sh
for updates in 2500 10000
do
  for mode in joint cross rope
  do
    for seed in 42 73
    do
      python -m labs.canvas "$mode" --seed "$seed" --steps "$updates" \
        --out "out/scenes/$updates"
    done
  done
done
python -c 'from labs.picture_study import assemble
assemble("out/scenes/2500", "out/scenes/10000", "out/scenes/captions.csv")'
python -m labs.picture_study pairs
python -m labs.picture_study train
python -m labs.picture_study evaluate
```

* `captions.csv` gives the last development loss and the outcome of 24 Euler steps (strength 1, meaning the conditional prediction alone) on 38 development phrases with two starts each, seed 208. The two budgets have separate schedules. `joint` and `cross` use adaptive layer normalisation. `rope` uses joint attention with a rotary clock. The three recipes do not have identical parameter counts. Training uses 206 phrases × 12 renderings, with seed 51 for positions, 12% empty captions and batch size 32. `scene.npz` is the 10,000-update joint model at seed 42.
* `scene_student.npz` is a reflow student starting at those weights. It trained for 1,200 updates (seed 607) on 2,472 teacher pairs with 50 steps, strength 1 and seed 414. A pair consists of a particular starting noise, its conditioning text and the endpoint reached from that very start. The training pair cache can be regenerated independently.
* `picture.csv` contains the guidance sweep on 152 development examples and the three test comparisons on 264 examples, with fixed noise seeds 655 and 952 respectively. Real reference codes use the corresponding seed plus one. Test timing is median seconds over three batched trials after a warm-up, including Transformer calls and integration. `colors`, `shapes` and `both` require agreement on both halves in order. `swapped` counts otherwise incorrect exact reversals. A template reader compares each half with 540 possible templates. `distance` is a fitted Gaussian distance on 48 pooled colour features. `scene_groups.csv` reports one exact agreement rate per unordered object pair, based on both orders, both wordings and six starts. The [group bootstrap](../metrics.py) uses seed 40 for 10,000 replicates.
* The paper-colour trial uses `python -m labs.palette --out out/paper.npz`. Add `--wide` to include the feed-forward, input and output projections, and `--steps 3000` for a longer training budget. Use a new file per setting. Both versions use rank 4, scale 2, seed 66 and the same 618 training scenes. The gallery uses the first eight development requests, sampling seed 208.

### Feature extractors

`vision.csv` uses the exact samples saved by `python -m labs.picture_study evaluate`. Each row compares a set of generated **decoded** codes with the decoded real codes from the same split. The byte conversion is identical for both sets. The [evaluation helper](../vision_scores.py) needs two local checkpoints. We do not redistribute them.

* [pytorch-fid](https://github.com/mseitzer/pytorch-fid) 0.3.0 uses the TensorFlow-compatible Inception network, 2,048-dimensional pooled features and its default resize. Put the [official weights](https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth) in the `checkpoints` subdirectory of `torch.hub.get_dir()`. Sample covariance uses divisor $n-1$. The distance uses float64 and a singular-value computation for small samples, avoiding the square root of a rank-deficient 2,048-square matrix.
* [OpenCLIP](https://github.com/mlfoundations/open_clip) 4.3.0 uses [ViT-B/32 trained on LAION-2B](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K), its validation preprocessing and the literal six-word caption. `cosine` and `reversed` are mean raw cosines with the supplied and relation-flipped prompts. `preferred` counts strict wins for the supplied prompt among `n_distinct` unambiguous requests. For generated images, flipping a request can accidentally correct a generation error. Check the `real` row separately.
* Reproduce in an optional environment containing project dependencies, matching Torch and torchvision builds, `open-clip-torch` and `pytorch-fid`. The helper verifies both checkpoint digests. With the Inception weights already in place, use the commands below. Choose a new study folder for repeats. Versions and interpolation choices matter when comparing FID. The tiny, highly correlated scene sets make poor benchmarks for general-purpose generators.

```sh
hf download laion/CLIP-ViT-B-32-laion2B-s34B-b79K open_clip_model.safetensors \
  --revision 1a25a446712ba5ee05982a381eed697ef9b435cf --local-dir data/clip
python -m labs.vision_scores --clip data/clip/open_clip_model.safetensors
```
