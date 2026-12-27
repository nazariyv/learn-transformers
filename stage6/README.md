# Stage 6 · Inference, experts and interpretation

Choose a branch after [Stage 3L](../stage3l/README.md). Each notebook starts in a fresh kernel with examples and exercises that work on the CPU. No Stage 5 checkpoint is required.

| Branch | Lesson | Prediction to make first |
|---|---|---|
| Serving | [01 · Quantisation](01_quantisation.ipynb) | How much space remains after you pay for scales and incomplete groups? |
| Serving | [02 · Batching and pages](02_serving.ipynb) | When can request C read its first token? |
| Serving | [03 · Speculative decoding](03_speculative_decoding.ipynb) | Which tokens can receive mass when the draft is rejected? |
| Serving | [04 · Fused kernels](04_fused_kernels.ipynb) | Does a padded row change the divisor? |
| Experts | [05 · Mixture of experts](05_mixture_of_experts.ipynb) | Can evenly loaded experts still drop assignments? |
| Interpretation | [06 · Sparse autoencoders](06_sparse_autoencoders.ipynb) | Would removing a feature active after a colon reduce the probability of a newline? |
| Parallel training | [07 · Two workers](07_parallel_training.ipynb) | When do equal worker weights bias a token average? |

## Reproduce the runs

The [recorded measurements and model files](../labs/results/README.md) are included. With the earlier Tiny Shakespeare data available, these commands regenerate them in `out`. Run from the repository root using the project environment. Each experiment expects a fresh destination.

```sh
python -m labs.inference
python -m labs.experts
python -m labs.features
```

The [scheduler](../labs/inference.py) counts ticks. Replace the tick model with measurements before making claims about a particular GPU. The [fused RMSNorm kernel](../labs/kernels.py) is forward only. Its CPU interpreter test needs Triton, which can be an optional dependency on some platforms. On Linux with Triton installed, run the two tests below separately. The second requires CUDA.

```sh
TRITON_INTERPRET=1 python -m labs.kernels
python -m labs.kernels
```

[Lesson 07](07_parallel_training.ipynb) also has an optional `python -m labs.parallel` demonstration. It launches two local CPU processes using PyTorch’s Gloo backend. It uses a temporary file to introduce the processes and needs local sockets. The DDP gradient calculation, a reduce-scatter and all-gather update, and the partitioned feed-forward layer are checked numerically. Only the first example runs a PyTorch distributed training wrapper. The other two show the underlying operations.

The CPU interpreter passed all six tested widths. The kernel compiled for the CUDA SM 120 target offline. The optional GPU timing cell in Notebook 04 is for measuring your own hardware. [The CS336 systems assignment](https://github.com/stanford-cs336/assignment2-systems) extends this work to profiling and multi-device training.

**Small project.** Combine branches 01–03. Pick a prompt set, estimate the space freed by four-bit weights, convert the difference into cache pages, and simulate both schedules under that capacity. Explain why increasing the number of simultaneous requests could raise throughput while hurting first-token delay. Compare the resulting prediction with actual measurements before trusting it.

For a different use of Transformer blocks, follow [the image foundations](../stage3/README.md) and then [Stage 7](../stage7/README.md).
