# Stage 3 · From noise to a requested digit

[Start with the two ink dots](01_from_noise_to_data.ipynb) or return to [the study guide](../STUDY.md#stage-3).

A printer that always puts its ink at the average location gets the mean right and draws neither dot. How could a network trained to predict *averages* ever do better? That question runs through the first three lessons. The last four use the answer to generate handwriting.

| Notebook | Try this with the code hidden |
|---|---|
| [01 · From noise to data](01_from_noise_to_data.ipynb) | Draw the path of the orange point and take two steps by hand. |
| [02 · Flow matching](02_flow_matching.ipynb) | Explain why two straight training paths can give a curved sampling path. |
| [03 · Diffusion and denoising](03_diffusion_and_denoising.ipynb) | Compare two noise processes that look identical in a single snapshot. |
| [04 · Images as tokens](04_images_as_tokens.ipynb) | Trace one pixel through a patch and back to the original image. |
| [05 · Diffusion Transformer](05_diffusion_transformer.ipynb) | Predict the order in which the first gradients reach the readout, gates and attention. |
| [06 · Conditional generation](06_conditional_generation.ipynb) | Specify exactly what stays fixed when comparing requests. |
| [07 · Latent diffusion](07_latent_diffusion.ipynb) | Draw the generation process and cross out everything needed only for training. |

## Working through a lesson

Open the notebook in JupyterLab from the repository root with `uv run jupyter lab`. Each lesson works in a fresh kernel with the notebook's folder as the working directory. [dit_layers.py](dit_layers.py) supplies completed earlier layers. You can stop between notebooks without saving any Python objects.

1. Predict the result on paper. Include a reason or a numerical example.
2. Replace `raise NotImplementedError(...)` and rerun the definition and the following check. **Open** means an exercise still needs an answer. **Agrees** means the check passed.
3. If you get stuck, open **Hint** first. Every exercise has a separate **Worked solution**. [dit_checks.py](dit_checks.py) contains the calculations used for feedback.
4. Change one thing and predict the consequence. A good test distinguishes two implementations that produce exactly the same shape.

The figures are embedded. For a printable copy, expand the derivations and answers you want to keep before printing the rendered notebook. Keep the Python files beside the notebooks for live experiments.

## Draw your own digits without training

In [07](07_latent_diffusion.ipynb), leave `RUN_TRAINING = False`, complete Exercise 7.5 and run the final experiment. For a preview, paste the worked solution for Exercise 7.5 into its code cell and use **Run All**. You can leave every earlier exercise open.

Set the requests to `[3, 1, 4, 1, 5, 9, 2, 6]`. Try identical starting noise, then independent noise. The two ones give you a built-in control.

The [small reference model](latent_digits.npz) contains the trained encoder, decoder, velocity model and two channel statistics from the CPU run in 07. It stores numeric arrays only, loaded by [dit_data.py](dit_data.py) with `allow_pickle=False`. It contains no training images. All seven worksheets can run offline after the initial Python environment setup.

## Optional training experiments

The real-image runs in 05–07 have `RUN_TRAINING = False` by default. Finish the relevant exercises, change the switch to `True` and run the remaining cells. The first training run downloads [the Keras MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) into `data/mnist.npz` at the repository root. The loader checks its SHA-256 digest. You can place that archive there yourself for offline training.

For a quick check use 8 updates for each step count. That tests the code path. Use the full settings to study the pictures. The [training loops](dit_train.py) send each batch to the model and keep the dataset on the CPU. In the image notebooks `device()` chooses CUDA, then Apple MPS, then CPU.

| Experiment | Default training updates | What to inspect |
|---|---:|---|
| 05 · Unconditional pixels | 15,000 | 40 Euler steps from a fixed noise batch |
| 06 · Requested pixels | 15,000 | Agreement and within-digit spread at four strengths |
| 07 · Autoencoder | 2,000 | Reconstruction error on 128 held-out digits |
| 07 · Requested codes | 3,500 | Direct decoding against 32 steps in code space |

Use `STEPS` in 05 and 06, and `VAE_STEPS` and `FIELD_STEPS` in 07. A training update changes weights. A sampling step changes a point, image or code with the weights fixed. Restarting the kernel clears your trained objects. The supplied reference file is never overwritten.

### Reproducing the figures

The reference runs use PyTorch on CPU with four threads. The first 55,000 MNIST training examples are used for fitting, the remaining 5,000 for validation. The original test split is untouched. Pixels are mapped to $[-1,1]$. The seven traced in 04 and 07 is validation example 3, counting from zero.

- The image models start with seed 42. Batch size is 64. Training minibatches use a dedicated generator seeded with 27. Each field evaluation on held-out data repeats the same 256 pairs using seed 28.
- For 05 and 06 the Transformer has four blocks, four heads, width 128 and patch side 4. In 07 it has three blocks, four heads, width 64 and patch side 1. The conditional models in 06 and 07 hide requests independently with probability 0.15.
- Sampling starts from seed 9. The CPU digit reader is trained independently with seed 81 and is used only after generation. It read 96.8% of the validation images correctly. Its agreement with a request is one diagnostic. Always inspect the actual samples.
- Hardware and library versions can change the results. Compare runs on the same data and starting noise. Errors in pixel space and errors in standardised code space have different units.

### What the CPU runs produced

| Model | Initial held-out error | Final held-out error | Measurement |
|---|---:|---:|---|
| 05 · Pixel field | 1.9197 | 0.1879 | Velocity MSE |
| 06 · Conditional pixel field | 1.9197 | 0.1727 | Velocity MSE with label dropout |
| 07 · Autoencoder | 1.0424 | 0.0237 | Pixel MSE after decoding the mean |
| 07 · Conditional code field | 1.9871 | 0.7025 | Standardised velocity MSE with label dropout |

The measurements are within-run diagnostics. In 06, the reader agreed with 186 of 200 requests at ordinary conditioning and all 200 at strength 2. In 07 it agreed with 198 of 200 at strength 2. The experiments use different representations and training budgets. Two extra matches are too little evidence to rank them.

### Attribution and further reading

The digit crops, patch annotations, averages and reconstructions in 04, 06 and 07 are adaptations of [MNIST by Yann LeCun and Corinna Cortes](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py). These adapted illustrations are shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The other diagrams and model samples were made for these lessons.

For the mathematics, the [MIT notes](https://diffusion.csail.mit.edu/2026/docs/lecture_notes.pdf) and [Flow Matching Guide](https://arxiv.org/abs/2412.06264) are useful companions. For the architecture, compare the [original DiT](https://arxiv.org/abs/2212.09748) with [rectified flow Transformers](https://arxiv.org/abs/2403.03206). Our image notebooks use a DiT-style network trained to predict velocity along the straight path from noise to data.

[Continue to colour images, captions and video](../README.md#advanced-generation).
