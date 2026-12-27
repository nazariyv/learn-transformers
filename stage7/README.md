# Stage 7 · Images and video

Start after the [Stage 3 latent digit generator](../stage3/07_latent_diffusion.ipynb). You can go straight here from Stage 3. All nine lessons work with a fresh kernel, the project environment and the included figures, measurements and small weights. You won't need to download any models to solve the exercises.

**Two ways through.** For the full sequence, follow the table. To build the small text-to-image model as soon as possible, read 04 and try the opening of 08. Return to 01–03 for the derivations and 06–07 before interpreting the capstone results.

| Lesson | Question to settle |
|---|---|
| [01 · Compression](01_compression.ipynb) | Does keeping more detail necessarily help a generator? |
| [02 · Image diffusion](02_image_diffusion.ipynb) | Can we change how much fresh noise each step uses without retraining? |
| [03 · Continuous time](03_continuous_time.ipynb) | How can Brownian and smooth trajectories share a distribution? |
| [04 · Caption attention](04_caption_attention.ipynb) | How does reversing word order change the image? |
| [05 · Video](05_video.ipynb) | Which clock describes the motion, and which clock controls denoising? |
| [06 · Distillation](06_distillation.ipynb) | What would let the same student take one long step? |
| [07 · Evaluation](07_evaluation.ipynb) | What happens when the correct pictures go to the wrong people? |
| [08 · Text to image](08_text_to_image.ipynb) | Can you reconstruct the trained model and decide whether to distil it? |
| [09 · Frozen encoders](09_frozen_encoders.ipynb) | How much data can you afford to read and how long would the training take? |

In 01–03, try each probability calculation on paper before opening the hint. For extra background see [Stanford CS236](https://cs236.stanford.edu/) and [MIT's diffusion and flow matching course](https://diffusion.csail.mit.edu/2026/). The course clock goes from noise at 0 to data at 1. Mark the direction before borrowing a formula.

## Run the experiments

`RUN_TRAINING` starts off false. The long runs and the published-model extensions are optional. Refer to the [measurement log](../labs/results/README.md#images-and-video) for seeds, interpretation and exact reproduction commands. Run the shell examples from the repository root with the normal project environment active. Use fresh output folders for new experiments.

* For MNIST training, first run `mnist_split()` from [Stage 3](../stage3/dit_data.py). Keep `data/mnist.npz` in place.
* For colour training, save the **binary** archive from the [University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html) at `data/cifar-10-binary.tar.gz`. The loader verifies its digest, reads the training batches directly and leaves the official test files alone.
* The caption and motion experiments render their own examples. The [scene code](../labs/scenes.py) defines the vocabulary, grouping, positions and template reader. The [model](../labs/canvas.py) sees noise, text and the clock. It never calls the renderer while drawing.
* To repeat the three curves in 08, use `python -m labs.memorisation`. The [method](../labs/results/README.md#captions) separates memorising a drawing from learning to follow the same caption at new positions. No data download is needed.
* The one-page [sample report](REPORT.md) records the small capstone's decisions. Read it after trying 08 to avoid giving away the comparison.

The digit illustrations use [MNIST by Yann LeCun and Corinna Cortes](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py). As in [Stage 3](../stage3/README.md), the adapted MNIST examples and reconstructions are shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The colour model uses [CIFAR-10 by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton](https://www.cs.toronto.edu/~kriz/cifar.html).

## Blind study

If you already have the sample ballot under `out/stage7/ballot/`, use its `choices.pdf` and record answers in a copy of `votes.csv`. Score the copy with `python -m labs.picture_study summary --out out/stage7/ballot --votes path/to/your-copy.csv`. The blank ballot has no recorded preferences.

Choose a criterion before showing any results. For instance, the ballot asks which image better matches the caption. To create a fresh two-page sheet for the 50-step teacher against the four-step student, run the following commands. By default they use the two included checkpoints.

```sh
python -m labs.picture_study evaluate
python -m labs.picture_study study
```

Give a willing evaluator only `out/picture_study/choices.pdf`. Keep `key.csv` separate. Record A, B or tie in `votes.csv` without changing item IDs. The scoring command is `python -m labs.picture_study summary`. It rejects an incomplete ballot. Eleven independent object families are represented once each. Report the question, sampling rule, ties, number of raters and uncertainty. A single person's preferences cannot establish a population preference. To compare a different baseline change the two input arrays before creating a new ballot. Leave the first ballot intact.

## Video lab

The local [disc model](../labs/video.py) is small enough to retrain on the CPU. For a separate GPU exercise use the [Wan 2.1 release](https://github.com/Wan-Video/Wan2.1) and its own environment. Read the [configuration](https://github.com/Wan-Video/Wan2.1/blob/main/wan/configs/wan_t2v_1_3B.py) and [sampling loop](https://github.com/Wan-Video/Wan2.1/blob/main/wan/text2video.py) first. Record the code revision and weight revision. With the local 1.3B checkpoint in the named folder, run from that repository.

```sh
python generate.py --task t2v-1.3B --size '832*480' --frame_num 81 \
  --ckpt_dir ./Wan2.1-T2V-1.3B --offload_model True --t5_cpu \
  --sample_shift 8 --sample_guide_scale 6 \
  --prompt "A white ball rolls steadily right across dark felt, fixed overhead camera."
```

Read the latent shape just before sampling. How many tokens are padding? Time text encoding, repeated DiT calls and VAE decoding separately, synchronising the GPU at both boundaries. Compare the video with a frozen first frame on both smoothness and motion. The 720p calculation in the worksheet is a cost exercise. Use 480p for the first 1.3B run. No Wan output or hardware timing is claimed here.

## Larger run

[The GPU run guide](LARGE.md) connects the 09 worksheet to local image-caption data, frozen FLUX.2 components, profiling, a 100-example memorisation test and a 128-to-256 continuation. It also covers the optional pretrained LoRA exercise. [The measurement log](../labs/results/README.md#feature-extractors) describes the Inception and OpenCLIP checks. Keep external weights, large caches and checkpoints outside version control.
