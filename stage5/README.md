# Stage 5 · Post-training

One request, several ways of teaching the model. Start with the same arithmetic task each time and make a prediction about **what could improve while the customer still gets the wrong reply**.

| Lesson | Practical test |
|---|---|
| [01 · Evaluation](01_evaluation.ipynb) | Build a split that keeps both orders of an arithmetic problem together. Catch malformed replies. |
| [02 · Supervised fine-tuning](02_supervised_finetuning.ipynb) | Draw the first gradient path from an answer to a prompt embedding. |
| [03 · Low-rank adaptation](03_low_rank_adaptation.ipynb) | Identify which factor gets the first gradient. Merge the two paths. |
| [04 · Preference learning](04_preference_learning.ipynb) | Find a checkpoint with a larger preference margin and worse service. |
| [05 · Group rewards](05_group_rewards.ipynb) | Explain why a group of entirely wrong replies gives no relative signal. |
| [06 · An open language model](06_open_model.ipynb) | Trace the tokenizer’s leading space, compare free replies against supplied answers and audit 18 runs. |

The first two notebooks depend on next-token probabilities and gradients. After 02, study 03–05 in any order. Lesson 06 connects them with a real pretrained model. [CS336 alignment](https://github.com/stanford-cs336/assignment5-alignment) and the [Hugging Face LLM course](https://huggingface.co/learn/llm-course/chapter11/1) offer larger follow-ups.

The [box-office implementation](../labs/boxoffice.py) has all the examples and checks in one place. Reproduce the [recorded experiments](../labs/results/README.md) from the project root with `python -m labs.boxoffice --out out/tickets` in a fresh folder. Runs include the ordinary lookup baseline. No pretrained download is involved.

<a id="final-test"></a>
## Reserve a final test

Before running this cell, write down your checkpoint, primary metric and decoding rule. These are alternatives for **different tasks**. Choose the relevant block rather than using the test set to decide between recipes. Run the code from the project root, or after a notebook setup cell.

For free-form three-token replies, this example evaluates the direct SFT checkpoint. Replace it with your selected model if you trained a different one.

```python
from labs import boxoffice as lab

chosen = lab.initial("sft")
answers = lab.report(chosen, "test")
print(len(answers), lab.rates(answers))
```

For one-number replies, this example fixes the update count, starting model and rollout seed. Report the initial and final expected reward and greedy accuracy. Keep the same decoding restriction on both.

```python
from labs import boxoffice as lab

chosen = lab.initial("sft")
before = lab.policy_score(chosen, lab.cases("test"))
history = lab.reinforce(chosen, steps=50, seed=21)
after = lab.policy_score(chosen, lab.cases("test"))
print(before, after)
```

The test contains 35 prompts from 18 unordered pairs. If you estimate uncertainty, resample whole pairs. A different set of phrasings or larger numbers would test another claim. Once you use this set to make a decision it becomes development data for that decision.

## Optional open-model lab

The [recorded runs](../labs/results/README.md#open-model) are sufficient for 06. To reproduce them, obtain the [base model](https://huggingface.co/Qwen/Qwen2.5-0.5B) at the listed revision. The following optional command uses the Hugging Face CLI and downloads about one GB. Set up the project first. Only the optional runs require Transformers.

```sh
hf download Qwen/Qwen2.5-0.5B --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
  --include 'model.safetensors' --include '*.json' --include 'merges.txt' \
  --local-dir data/base
```

The [runner](../labs/open_chat.py) uses a plain Guest/Clerk dialogue protocol and the same split of number pairs. It requires a local Transformers-compatible folder with a tokenizer and safetensors weights. It performs no downloads. These examples use `uv run --with` to isolate the optional Transformers dependency. Leave out `--device cuda` to reproduce the CPU protocol. Allow space for a merged checkpoint of about 2 GB per saved run. Use `--metrics-only` to keep just the JSON when the weights are not needed for another run. Each output path must be new.

1. Inspect `request`, `examples` and one decoded training row. We supply our own roles for a base model, append a stop token and score the completion only. Check the token boundary if you replace this with a pretrained chat template.
2. Compare full SFT with rank-eight adapters on the same batches. The rates below are starting values for a pilot. Log timings, memory and direct exact matches. Measure a fresh baseline for each. When comparing adapter overhead, include the frozen model. The saved model has its adapters merged.
3. For DPO start from the chosen SFT folder. Every pair contains the same answer in two styles. The runner precomputes the initial reference scores. Audit generated replies for numerical errors even if the pairwise loss falls.
4. For a one-action reward lab the runner asks for the **last digit** and checks that the digits 0–9 are distinct single tokens. It uses a fresh group on each update, so the probability ratio starts at one. Extend it to two updates per group to exercise clipping as in Notebook 05.

```sh
uv run --with "transformers>=5,<6" python -m labs.open_chat \
    data/base out/sft --device cuda --steps 20 --lr 0.00002
uv run --with "transformers>=5,<6" python -m labs.open_chat \
    data/base out/adapter --device cuda --steps 20 --rank 8 --lr 0.0002
uv run --with "transformers>=5,<6" python -m labs.open_chat \
    out/sft out/pairs --device cuda --phase dpo --steps 5 --rank 8 --lr 0.00003
uv run --with "transformers>=5,<6" python -m labs.open_chat \
    out/sft out/digit --device cuda --phase group --steps 10 --rank 8 --lr 0.00003
```

The runner writes metrics and settings to `experiment.json`. The first five lessons use a small decoder trained here. Lesson 06 uses a pretrained base model. For the controlled comparison repeat the first two commands at **each** of `--lr 0.000002`, `--lr 0.00002` and `--lr 0.0002` with seeds 19, 41 and 73 using `--seed`. Choose a separate folder for each run. The two continuation examples use the full update at seed 19 and rate 0.00002.

[Continue to Stage 6](../stage6/README.md) once you can state exactly which response distribution each score measures.
