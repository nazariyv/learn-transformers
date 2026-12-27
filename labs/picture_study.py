"""Build a four-step sampler and evaluate on entire, preassigned prompt lists.

Run from the repository root. See Stage 7 for the protocol and definitions.
The feature distances here use pooled pixels. The reader compares templates.
"""

import argparse
import copy
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import canvas, images, scenes
from .boxoffice import write
from .practice import ROOT, load_weights, save_weights


def starts(split, repeats, seed):
    requests = scenes.captions(split) * repeats
    noise = torch.randn(
        len(requests), 3, 16, 16, generator=torch.Generator().manual_seed(seed)
    )
    return requests, noise


@torch.no_grad()
def make_pairs(model, *, repeats=12, seed=414, steps=50, batch=48):
    requests, z = starts("train", repeats, seed)
    ids = scenes.ids(requests)
    device = next(model.parameters()).device
    targets = []
    for i in range(0, len(requests), batch):
        clean = canvas.sample(
            model, z[i : i + batch].to(device), ids[i : i + batch].to(device), steps
        )
        targets.append(clean.cpu())
    return z, torch.cat(targets), ids


def train_student(model, pairs, *, steps=1200, batch=32, seed=607):
    """Regress on the displacement to this noise draw's own teacher endpoint."""
    z, targets, ids = pairs
    student = copy.deepcopy(model).train().requires_grad_(True)
    average = copy.deepcopy(model).eval().requires_grad_(False)
    device = next(model.parameters()).device
    opt = torch.optim.AdamW(
        student.parameters(), lr=0.00015, betas=(0.9, 0.95), weight_decay=0.01
    )
    rng = torch.Generator().manual_seed(seed)
    for i in range(steps):
        idx = torch.randint(len(z), (batch,), generator=rng)
        t = torch.rand(batch, generator=rng)
        loss = canvas.objective(
            student,
            targets[idx].to(device),
            ids[idx].to(device),
            z[idx].to(device),
            t.to(device),
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for a, b in zip(average.parameters(), student.parameters(), strict=True):
                a.lerp_(b, 0.025)
        if (i + 1) % 200 == 0 or i + 1 == steps:
            print("student", i + 1, loss.item(), flush=True)
    return average


def reference():
    student = canvas.reference()
    return load_weights(student, images.RESULTS / "scene_student.npz")


def assemble(short, long, target):
    """Join complete independent training runs. Keep both seeds and both budgets."""
    rows = []
    for budget, folder in [(2500, short), (10000, long)]:
        for method in ("joint", "cross", "rope"):
            config = canvas.Config(
                attention="cross" if method == "cross" else "joint",
                time="rope" if method == "rope" else "adaln",
            )
            with torch.device("meta"):
                params = sum(p.numel() for p in canvas.CaptionFlow(config).parameters())
            for seed in (42, 73):
                prefix = method + "_" + str(seed)
                with (Path(folder) / (prefix + ".csv")).open(newline="") as f:
                    last = list(csv.DictReader(f))[-1]
                if int(last["step"]) != budget:
                    raise ValueError(f"Expected {budget} steps for {prefix}.")
                with (Path(folder) / (prefix + "_scores.csv")).open(newline="") as f:
                    measurements = next(csv.DictReader(f))
                rows.append(
                    {
                        "budget": budget,
                        "mode": method,
                        "seed": seed,
                        "params": params,
                        "loss": last["val"],
                        "train_seconds": last["seconds"],
                        **measurements,
                    }
                )
    write(rows, target)


def groups(scores, requests, split):
    keys = [tuple(sorted(scenes.order(row))) for row in requests]
    return torch.stack(
        [
            scores[[i for i, k in enumerate(keys) if k == key]].double().mean()
            for key in scenes.partitions()[split]
        ]
    )


@torch.no_grad()
def compare(teacher, student, folder):
    """Time only batched sampling on CPU. Use the median of three timed trials."""
    from . import metrics

    folder = Path(folder)
    if (folder / "picture.csv").exists():
        raise FileExistsError("Use a separate output folder for the next comparison.")
    bank = scenes.templates()
    rows = []
    for split, repeats, seed in [("dev", 4, 655), ("test", 6, 952)]:
        requests, z = starts(split, repeats, seed)
        x, tokens, real_requests = scenes.cache(split, repeats, seed + 1)
        assert requests == real_requests
        expected = torch.tensor([scenes.order(q) for q in requests])
        truth = scenes.classify(x, bank)
        print("Reader on real", split, scenes.metrics(truth, expected), flush=True)
        real = scenes.distance_features(x)
        if split == "dev":
            options = [
                ("teacher", teacher, 24, w) for w in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
            ]
        else:
            options = [
                ("teacher", teacher, 50, 1.0),
                ("teacher", teacher, 4, 1.0),
                ("student", student, 4, 1.0),
            ]
        tasks = {}
        for kind, net, steps, w in options:
            canvas.sample(net, z, tokens, 1, w)
            elapsed = []
            for _ in range(3 if split == "test" else 1):
                tic = time.perf_counter()
                pred = canvas.sample(net, z, tokens, steps, w)
                elapsed.append(time.perf_counter() - tic)
            label = scenes.classify(pred, bank)
            ans = scenes.metrics(label, expected)
            fd = metrics.frechet(real, scenes.distance_features(pred))
            correct = (label == expected).all(1)
            tasks[f"{kind}_{steps}_{w}"] = pred.numpy()
            row = {
                "split": split,
                "model": kind,
                "steps": steps,
                "strength": w,
                "n": len(z),
                "seconds": round(float(np.median(elapsed)), 4),
                "distance": fd.item(),
                "real_match": (truth == expected).all(1).float().mean().item(),
                **ans,
            }
            print(row, flush=True)
            rows.append(row)
            if split == "test":
                units = groups(correct, requests, split)
                if steps == 50:
                    baseline = units
                else:
                    print(
                        "Group difference vs 50 steps",
                        metrics.paired_interval(units, baseline),
                    )
        np.savez_compressed(folder / f"{split}.npz", real=x.numpy(), **tasks)
    write(rows, folder / "picture.csv")


def group_scores(folder):
    """Save the grouping units used in the paired bootstrap."""
    requests = scenes.captions("test") * 6
    expected = torch.tensor([scenes.order(c) for c in requests])
    rows = [{"group": i} for i in range(len(scenes.partitions()["test"]))]
    bank = scenes.templates()
    with np.load(Path(folder) / "test.npz", allow_pickle=False) as images:
        for name in ("teacher_50", "teacher_4", "student_4"):
            pred = scenes.classify(torch.from_numpy(images[name + "_1.0"]), bank)
            values = groups((pred == expected).all(1), requests, "test")
            for row, v in zip(rows, values, strict=True):
                row[name] = v.item()
    write(rows, Path(folder) / "scene_groups.csv")


def blind_sheet(folder, seed=729):
    """One comparison per held-out unordered object pair. Keep key.csv private."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    rng = random.Random(seed)
    requests = scenes.captions("test")
    with np.load(folder / "test.npz", allow_pickle=False) as arrays:
        teacher = scenes.decode(
            torch.from_numpy(arrays["teacher_50_1.0"][: len(requests)])
        )
        student = scenes.decode(
            torch.from_numpy(arrays["student_4_1.0"][: len(requests)])
        )
    indices = []
    for pair in scenes.partitions()["test"]:
        options = [
            i for i, q in enumerate(requests) if tuple(sorted(scenes.order(q))) == pair
        ]
        indices.append(rng.choice(options))
    rng.shuffle(indices)
    key = []
    votes = []
    sheet = folder / "choices.pdf"
    private = folder / "key.csv"
    ballot = folder / "votes.csv"
    if any(p.exists() for p in (sheet, private, ballot)):
        raise FileExistsError(
            "An existing ballot may contain responses. Use a fresh folder."
        )
    with PdfPages(sheet) as pdf:
        for page in range(0, len(indices), 6):
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(
                0.06,
                0.955,
                "Which picture best matches the caption?",
                fontsize=18,
                weight="bold",
                color="#172e46",
            )
            fig.text(
                0.06,
                0.925,
                "Circle A or B for each request. Mark tie if equally good or equally poor.",
                fontsize=11,
                color="#3e576d",
            )
            for j, idx in enumerate(indices[page : page + 6]):
                n = page + j + 1
                y = 0.83 - 0.139 * j
                left = rng.choice(["teacher", "student"])
                key.append({"item": n, "left": left, "caption": requests[idx]})
                votes.append({"item": n, "choice": ""})
                fig.text(
                    0.06,
                    y + 0.012,
                    f"{n:02d}    {requests[idx]}",
                    fontsize=11.5,
                    color="#172e46",
                    weight="bold",
                )
                fig.text(
                    0.115,
                    y - 0.032,
                    "A          B          tie",
                    fontsize=12,
                    color="#3e576d",
                )
                pair = [teacher[idx], student[idx]]
                if left == "student":
                    pair.reverse()
                for k, pic in enumerate(pair):
                    ax = fig.add_axes((0.57 + 0.208 * k, y - 0.058, 0.161, 0.114))
                    ax.imshow(pic.permute(1, 2, 0))
                    ax.axis("off")
                    ax.set_title(
                        "AB"[k], fontsize=11, weight="bold", color="#172e46", pad=3
                    )
            fig.text(
                0.06,
                0.026,
                f"Image preference study     /     Sheet {1 + page // 6}",
                fontsize=10,
            )
            pdf.savefig(fig)
            plt.close(fig)
    write(key, private)
    write(votes, ballot)


def summary(folder, votes):
    from .metrics import wilson

    def read_table(path):
        with path.open(newline="") as handle:
            return list(csv.DictReader(handle))

    truth = read_table(folder / "key.csv")
    rows = read_table(votes or (folder / "votes.csv"))
    labels = {r["item"]: r["left"] for r in truth}
    if len(rows) != len(labels) or {r["item"] for r in rows} != set(labels):
        raise ValueError(
            "One response is required per item. Check missing or duplicate IDs."
        )
    counts = {"student": 0, "teacher": 0, "tie": 0}
    for r in rows:
        vote = r["choice"].strip().lower()
        if vote == "tie":
            counts["tie"] += 1
        elif vote in ("a", "b"):
            won = (labels[r["item"]] == "student") == (vote == "a")
            counts["student" if won else "teacher"] += 1
        else:
            raise ValueError("Record A, B or tie for each comparison before scoring.")
    total = counts["student"] + counts["teacher"]
    print(counts)
    if total:
        print(
            "Student share of decisive votes",
            counts["student"] / total,
            "approximate Wilson 95% interval",
            wilson(counts["student"], total),
        )
    else:
        print("No decisive votes. A conditional win rate is undefined.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", choices=["pairs", "train", "evaluate", "study", "summary"]
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "picture_study")
    parser.add_argument("--votes", type=Path)
    args = parser.parse_args()
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / "pairs.npz"
    dest = folder / "scene_student.npz"
    teacher = canvas.reference().to(args.device)
    if args.task == "pairs":
        if cache.exists():
            raise FileExistsError(cache)
        z, x, ids = make_pairs(teacher)
        np.savez_compressed(cache, z=z.numpy(), x=x.numpy(), ids=ids.numpy())
        print("Teacher pairs", len(x), flush=True)
    elif args.task == "train":
        if dest.exists():
            raise FileExistsError(dest)
        with np.load(cache, allow_pickle=False) as rows:
            pairs = tuple(torch.from_numpy(rows[k]) for k in ("z", "x", "ids"))
        student = train_student(teacher, pairs)
        save_weights(student, dest)
    elif args.task == "evaluate":
        student = (
            load_weights(canvas.reference(), dest) if dest.exists() else reference()
        )
        compare(teacher.cpu(), student, folder)
        group_scores(folder)
    elif args.task == "study":
        blind_sheet(folder)
    else:
        summary(folder, args.votes)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
