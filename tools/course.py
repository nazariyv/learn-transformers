"""The active route. The archived backpropagation drafts are personal notes."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("1", "2", "3", "3l", "4", "5", "6", "7")


def lessons(stage):
    if stage not in STAGES:
        raise ValueError(f"Choose a stage from {STAGES}.")
    folder = ROOT / ("stage" + stage)
    if stage == "1":
        return sorted(folder.glob("0[1-4]_*.ipynb")) + [
            folder / "05_backpropagation.ipynb"
        ]
    return sorted(folder.glob("[0-9][0-9]_*.ipynb"))
