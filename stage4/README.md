# Stage 4 · Scaling experiments

You get a fixed amount of compute. How much would you spend on weights, how much on training examples, and how confident are you in that decision?

| Lesson | Decision |
|---|---|
| [01 · Measuring scale](01_measuring_scale.ipynb) | Choose a unit of work and check when it stops being a good price. |
| [02 · Compute-optimal training](02_compute_optimal.ipynb) | Solve a constrained optimisation problem, then see where the measured grid ends. |
| [03 · Extrapolation](03_extrapolation.ipynb) | Seal the largest budget, make a prediction and compare paired runs. |
| [04 · Width transfer](04_width_transfer.ipynb) | Tune a small network and grade the decision at a larger width. |
| [05 · Data mixtures](05_data_mixtures.ipynb) | Keep the same training budget and change the relative importance of names and plays. |

The [CS336 scaling assignment](https://github.com/stanford-cs336/assignment3-scaling) offers a larger decision problem once you can defend these choices. The [recorded measurements](../labs/results/README.md) are included. No downloads or saved notebook variables are required.

## Repeating an experiment

With Stage 2's text available, run from the repository root in the project environment. Use fresh output paths. The full scaling grid includes several long runs at small widths.

```sh
python -m labs.runs scale --out out/grid
python -m labs.scaling --out out/width.csv
python -m labs.mixtures --out out/mixtures.csv
```

The last experiment also needs the names file from Stage 1. Add `--seeds 11` to the first or last command for just one seed. See [the training loop](../labs/runs.py) and [the width experiment](../labs/scaling.py). The saved tables use all four seeds. Keep the original tables intact as a control.

For a follow-up, replace the nominal compute budget with actual time on your machine. Repeat a pilot at each width to estimate seconds per step. Reserve time for validation, pick a common time limit, choose update counts **before** opening the new losses, and rerun the schedules at those counts. Does the best width move?

[Continue to post-training](../stage5/01_evaluation.ipynb) once you can distinguish variation between seeds from error caused by the assumed form of a curve.
