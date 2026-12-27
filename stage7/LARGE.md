# Optional image training on one GPU

The [small capstone](08_text_to_image.ipynb) is the place to practise. The [last worksheet](09_frozen_encoders.ipynb) is the place to size a real run. The steps below are for a local dataset and local weights. No paid service is needed.

**What was verified here.** A CPU test used the published FLUX.2-klein VAE and tokenizer. The packed and normalised codes agreed with Diffusers for 128 and 256 pixels. A tiny random Qwen3 with the same tokenizer verified the caption-template and layer-selection code against Diffusers. The cache resumed after six of sixteen rows, and a small trainer reproduced every weight across a restart. Both attention clocks, resolution transfer, decoding saved grids and the free-prompt path ran locally. These plumbing tests have no bearing on the quality or speed of a full-size model. The larger Qwen checkpoint and a full photographic training run are optional.

## 1 · Choose data and a storage budget

Work in an isolated environment for the optional packages. Keep the regular project kernel for the course. The following Linux example uses `uv` from the project root. Select a Torch build appropriate to your driver from [PyTorch's installation selector](https://pytorch.org/get-started/locally/) if your environment needs a different wheel. The encoder tests used Diffusers 0.43.0 and Transformers 5.20.2.

```sh
mkdir -p external
uv venv --python 3.12 external/images-venv
source external/images-venv/bin/activate
uv pip install torch numpy matplotlib requests pillow \
  diffusers transformers accelerate safetensors huggingface-hub
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The reference pipeline is [Flux2KleinPipeline](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py). When ready to use the **full** encoder, the next command downloads several GB. It requests the two frozen components and tokenizer. The denoising Transformer will be your own. Read the [model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) first. The revision is the one used for the image encoder check.

```sh
hf download black-forest-labs/FLUX.2-klein-4B \
  --revision e7b7dc27f91deacad38e78976d1f2b499d76a294 \
  --include 'vae/*' --include 'tokenizer/*' --include 'text_encoder/*' \
  --local-dir data/klein
```

Prepare `data/pairs.csv` with one row per image. Paths are relative to the CSV. An optional group identifies related images you want to keep in one partition. For example, several crops of the same desk should share a group.

```csv
file,caption,split,group
images/a.jpg,"a closed green book beside a mug",train,desk01
images/b.jpg,"a red umbrella on a stone step",dev,steps04
images/c.jpg,"two white boats on a lake",test,lake07
```

Supply your own images and captions. The rows above illustrate the schema. Use a small pilot with at least 100 training examples first. For a larger run choose the size **after** profiling. The original target was 200k–500k examples. Keep a development set for decisions and 5,000 test examples for final evaluation. [Text-to-image-2M](https://huggingface.co/datasets/jackyhate/text-to-image-2M) is a possible starting point. Inspect the card, terms and provenance yourself before selecting data. Verify that centre-cropping leaves the caption true.

The [cache builder](../labs/frozen.py) checks that file paths, normalised captions and declared groups stay in one partition. It cannot identify all near duplicates. It retains one dense caption representation per row, including template padding. A 128-position single-layer cache with both image sizes costs about 137 GiB per 200k pairs. Allow space for raw data, encoder weights, multiple checkpoints and temporary files.

## 2 · Verify ten rows before committing to the cache

```sh
python -m labs.frozen data/pairs.csv data/klein out/pilot_cache \
  --device cuda --batch 4 --layers 27 --length 128 --sides 128 256
python -m labs.render_scene data/klein out/roundtrip.png \
  --device cuda --cache out/pilot_cache --side 128 --rows 0 1 2 3 4 5 6 7 8 9
```

Use a small pilot CSV for this first complete cache. The plot pairs originals with decoded codes. Read the JSON caption list alongside. Look for a transposed grid, wrong colours, padding artefacts, a systematic caption offset and clipping of long captions. Compare against the centre crop used by the encoder.

The cache stores bfloat16 bit patterns in memory-mapped NumPy arrays. Caption dropout substitutes the separately encoded empty request. `--layers 9 18 27` triples the text width. Use a separate cache and a new input projection when changing layers. Keep the model files, source images, CSV and paths unchanged when resuming. The builder checks the CSV digest and settings. It reuses completed batches and does not hash every image or weight file. Run the same command to resume. An already complete destination is protected.

## 3 · Measure and debug

```sh
python -m labs.train_scene out/pilot_cache out/profile \
  --device cuda --width 256 --heads 4 --depth 4 --batch 8 --steps 100
python -m labs.train_scene out/pilot_cache out/fit100 \
  --device cuda --width 256 --heads 4 --depth 4 --batch 8 --steps 2500 \
  --subset 100 --interval 500
python -m labs.render_scene data/klein out/fit100.png --device cuda \
  --cache out/pilot_cache --side 128 --grid out/fit100/grid_00002500.npz
```

Use `trace.json` to compare the first ten steps with the last ninety. The window includes reading, host preparation, device copies, training and synchronisation. `read_seconds` covers batch construction on the host. Validation, generation and saving happen outside the timed steps. Time those too before forecasting a week. For a short pilot the operating system may cache the entire dataset in RAM. Repeat with a larger working set.

The overfit grids compare the first training captions with samples from fixed noise. Exact pixel recovery from a caption is not required. If unrelated prompts all give the same picture, check the text projection, correspondence of cache rows and the fraction dropped. If the output looks like noise, verify time direction and whether the final readout has begun to move. The numerical argument in 09 explains why the [trainer](../labs/train_scene.py) keeps weights in float32. On CUDA it autocasts the forward pass to bfloat16.

A historical RTX 5090 test in the project plan measured about 690 and 360 images/s at 128 and 256 pixels for 12 blocks, or 480 and 230 for 16 blocks. Those were random inputs with batch 32 and 128 caption tokens, without compilation. The current models differ in size and read cached data. Use the old figures only to ask which costs your own pilot includes.

## 4 · Transfer to a larger grid

The next commands illustrate a plan. Choose actual counts, widths and batch sizes from your measurements. Create `out/main_cache` from the full CSV with the same layers, template and two resolutions. Start clean after the overfit test.

```sh
python -m labs.train_scene out/main_cache out/base128 \
  --device cuda --side 128 --width 1024 --heads 16 --depth 12 --batch 8 \
  --steps 50000 --interval 2000 --schedule uniform --time adaln
python -m labs.train_scene out/main_cache out/base256 \
  --device cuda --side 256 --width 1024 --heads 16 --depth 12 --batch 8 \
  --steps 25000 --interval 1000 --schedule uniform --time adaln \
  --warm out/base128/average.npz
python -m labs.render_scene data/klein out/first_prompt.png \
  --device cuda --run out/base256 --strength 1.5 --steps 32 \
  --prompt "an orange cat on a desk" "a black cat on a desk"
```

A **warm start** loads the averaged weights into a compatible architecture with a fresh optimiser and a new schedule. A **resume** repeats the exact command in an existing run folder, using `checkpoint.pt` including the optimiser and random state. `--stop-after 100` lets you test the latter without shortening the planned schedule. Use trusted local checkpoints only. Sampling requires the completed run's `average.npz`, except when decoding a saved grid. Use a distinct output filename for each gallery.

A 12-block, width-1,024 model here has 232.7M parameters with an adaptive clock and 154.0M with the rotary clock. Measure both separately. Cut the batch or width before choosing a multi-day budget. With two matching seeds, run `--time rope` against `--time adaln`. Compare against seed variation. Only after that, fix the winning recipe and test `--schedule logit-normal`. The trainer evaluates on a fixed uniform development draw to make the two schedules comparable.

## 5 · Compare with the source and write the result

Review the [DiffSynth tutorial](https://diffsynth-studio-doc.readthedocs.io/en/latest/Research_Tutorial/train_from_scratch.html) and [training code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/train_from_scratch/train.py). Translate its noise clock and target. Trace the dtype of a stored parameter after an optimiser step. Find where empty captions would enter the training data. A positive-only loss fragment by itself does not establish whether a preprocessed dataset already contains dropped captions. Check that before assuming guidance will work.

For a final study draw the same held-out requests at strengths 0, 1, 1.5 and 2. Use [the feature extractors](../labs/vision_scores.py) on real and generated images after identical resizing. Keep the same sample count and record the exact checkpoint versions. Save individual label flips or semantic failures. Include the original model run at four steps as a control when comparing against a distilled model. [Lesson 08](08_text_to_image.ipynb) gives the small completed version. The [paired endpoint code](../labs/picture_study.py) illustrates reflow on a restricted vocabulary. Its fixed scene dimensions and labels apply to that small experiment only.

## A shorter pretrained adaptation exercise

After 04, try a separate run of the [Diffusers text-to-image LoRA tutorial](https://huggingface.co/docs/diffusers/training/lora). Use its matching example script, dependencies, base checkpoint family and a small local set of captioned images you can use. The text-to-image script in that guide targets a Stable Diffusion U-Net. For a DiT choose an example specifically supporting the chosen architecture. Keep a fixed prompt list and compare outputs before adaptation, with adapters enabled, and again with them disabled. Write down two properties you want preserved and one change you expect. Compare that result with the paper-colour experiment in 04.
