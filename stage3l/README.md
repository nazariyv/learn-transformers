# Stage 3L · Modern language models

Start with the [Stage 2 GPT](../stage2/04_gpt_from_scratch.ipynb). You can take this route independently of the image notebooks. Keep one question in mind as you work. **Should this change preserve the answer or change what the model learns?**

| Lesson | Try this before opening the code |
|---|---|
| [01 · Residual stream](01_residual_stream.ipynb) | Erase the output projections. What can still pass through? |
| [02 · Rotary attention](02_rotary_attention.ipynb) | Move two tokens seven places together. Which quantity is unchanged? |
| [03 · Cached decoding](03_cached_decoding.ipynb) | Draw the two rows needed after a three-token prompt. |
| [04 · Efficient attention](04_efficient_attention.ipynb) | Combine two weighted averages with different units. |
| [05 · Optimisation](05_optimisation.ipynb) | Predict the first AdamW step when the gradient is zero. |
| [06 · Train and evaluate](06_training_a_decoder.ipynb) | Explain how the shortest answer can win on total probability and lose on the average. |

Use a fresh kernel for each notebook. Replace the marked line, then run the definition and its check. A worked solution sits below each exercise. The sequence follows [Stanford CS336's basics](https://github.com/stanford-cs336/assignment1-basics) and [systems](https://github.com/stanford-cs336/assignment2-systems) questions. The examples and measurements here use our own [decoder](../labs/decoder.py).

## Reproduce the evidence

The [recorded runs](../labs/results) and weights in `theatre.npz` are sufficient for the exercises. To retrain, use Stage 2's `load_shakespeare()` first. Run these commands from the repository root with the project environment active. Give each repeat a fresh output folder.

```sh
python -m labs.runs ablation --out out/changes
python -m labs.runs optim --out out/optimisers
```

For a short test add `--seeds 11`. Each seed uses common training windows across designs. Each CSV row records the cumulative number of scored tokens, an estimated compute count, training seconds excluding validation, the most recent batch loss, the pre-clipping gradient norm and loss on the same validation windows. The [method and limitations](../labs/results/README.md) matter more than the last decimal.

<a id="larger-run"></a>
## Optional larger run

The [single-device lab](../labs/large.py) has 12 blocks of width 768, 12 heads, context 1,024 and 50,257 token types. It uses learned absolute positions, tied input and output embeddings, biases, LayerNorm and GELU. The architecture has 124,439,808 parameters. Compare it line by line with [Karpathy's training script](https://github.com/karpathy/build-nanogpt/blob/master/train_gpt2.py). Differences include the unpadded vocabulary, exact GELU, dataset preparation, evaluation schedule and single-device loop. Treat it as a fresh training experiment.

1. **Prove the loop works.** From the repository root, run the following on the CPU. The first invocation stops at update 2 of 5. The second finishes the same run. The third is an uninterrupted control. Compare loss, gradient norm and final weights. Random token IDs here test the mechanics only.

```sh
python -m labs.large --smoke --out out/resumed --stop-after 2
python -m labs.large --smoke --out out/resumed --resume
python -m labs.large --smoke --out out/control
```

2. **Prepare disjoint data.** Use an authorised local copy of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu). Record the subset, revision, language filters and document IDs. Group duplicates and split documents before packing. Keep validation and an untouched test set outside training. For the helper below supply UTF-8 JSON Lines files with one `text` field per document. It prefixes each document with the GPT-2 end token and stores contiguous 16-bit IDs. The first use of tiktoken's GPT-2 vocabulary may need network access. Attention can read across the document separator within a training window.

```python
from labs.large import pack_jsonl

pack_jsonl("data/train.jsonl", "data/web/train")
pack_jsonl("data/val.jsonl", "data/web/val")
```

3. **Price a pilot.** Use a fresh directory. Start with two sequences per microbatch. Confirm memory use, loss and throughput with the actual files. The GPU path uses bfloat16 autocast and float32 model weights. In `metrics.jsonl`, `seconds` measures one update including data transfer and excluding validation and checkpointing. Ignore the first few timings when estimating steady throughput. Profile validation, disk reads and checkpoint writes separately.

```sh
python -m labs.large --device cuda --train data/web/train --val data/web/val \
    --updates 100 --batch 2 --accumulate 4 --out out/pilot
```

4. **Budget a longer run.** A batch of 8 and accumulation of 64 mean 524,288 targets per update. If 8 do not fit, try 4 and 128. At that rate 19,073 complete updates use just under ten billion tokens. Allow at least one additional token for the last target. The raw token IDs alone need about 20 GB. The loop checks there is enough data before starting. Reserve space for optimizer states and two checkpoints as well. Verify the losses and estimated duration before choosing to start a long run.

```sh
python -m labs.large --device cuda --train data/web/train --val data/web/val \
    --updates 19073 --batch 8 --accumulate 64 --val-batches 16 \
    --evaluate-every 250 --out out/web-run --stop-after 100
```

To continue from the last saved step, repeat the same configuration with `--resume` and omit `--stop-after 100`. Keep the underlying data files unchanged. A crash between checkpoints can leave extra log entries. Use the last record per update. This loop keeps the latest checkpoint. Copy any milestone you want to preserve to a separate location before resuming.

5. **Measure completions.** On the final resume, add `--hellaswag data/hellaswag_val.jsonl` for a local labelled [validation file](https://github.com/rowanz/hellaswag). The scorer takes `ctx`, encodes each choice separately with one leading space and compares both total and per-token log probability. It reports how many examples exceeded the context. Compare with the [completion protocol](https://github.com/karpathy/build-nanogpt/blob/master/hellaswag.py). Prompt formatting, token counts, checkpoint selection and data overlap all affect the result.

Follow [Stage 4](../stage4/01_measuring_scale.ipynb) to decide where another unit of compute would help.
