"""Check the course structure or run trusted notebooks without saving their outputs."""

import argparse
import re

import nbformat
from course import ROOT, STAGES, lessons
from nbclient import NotebookClient

ANSWER = re.compile(r"Worked solution.*?```python\n(.*?)\n```", re.DOTALL)


def answer(notebook, index):
    # In Stage 1 the check comes before the hint. Later lessons put it after.
    help_cell = next(
        c for c in notebook.cells[index + 1 :] if c.cell_type == "markdown"
    )
    match = ANSWER.search(help_cell.source)
    if match is None or "Hint" not in help_cell.source:
        raise ValueError(f"Missing worked answer or hint near {help_cell.id}")
    return match.group(1)


def prepare(path, worked):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    checks = []
    count = 0
    for i, cell in enumerate(notebook.cells):
        if cell.cell_type == "markdown":
            for target in re.findall(r"\]\(([^)]+)\)", cell.source):
                if target.startswith("attachment:"):
                    name = target.removeprefix("attachment:")
                    if name not in cell.get("attachments", {}):
                        raise ValueError(f"Missing figure {name} in {path}")
                elif (
                    not target.startswith(("https://", "http://", "#"))
                    and not (path.parent / target.split("#")[0]).exists()
                ):
                    raise FileNotFoundError(f"{path} points to {target}")
            continue
        if cell.cell_type != "code":
            continue
        tags = cell.metadata.get("tags", [])
        if "exercise" in tags:
            count += 1
            if worked:
                cell.source = answer(notebook, i)
        if "check" in tags:
            checks.append(cell)
        compile(cell.source, f"{path.name} / {cell.id}", "exec")
        cell.outputs = []
        cell.execution_count = None
    if count != len(checks):
        raise ValueError(f"{path} has {count} exercises and {len(checks)} checks.")
    return notebook, checks


def execute(path, notebook, checks, worked):
    client = NotebookClient(
        notebook,
        timeout=900,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    )
    client.execute()
    open_count = 0
    for cell in checks:
        text = "".join(o.get("text", "") for o in cell.outputs)
        if not worked and "Open ·" in text:
            open_count += 1
        elif not ("Agrees ·" in text or "✅" in text):
            raise AssertionError(f"Check {path.name} / {cell.id} did not pass.")
    print(f"    {len(checks) - open_count} passed, {open_count} open", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stages", nargs="*", metavar="STAGE", help="1 2 3 3l 4 5 6 7 (all by default)"
    )
    parser.add_argument(
        "--run",
        choices=("current", "worked", "both"),
        help="Start a new kernel for each copy. Only run trusted notebooks.",
    )
    parser.add_argument(
        "--lesson", type=int, help="Choose one lesson number within a stage."
    )
    args = parser.parse_args()
    if args.lesson is not None and len(args.stages) != 1:
        parser.error("Specify one stage with --lesson.")
    total = 0
    for stage in args.stages or STAGES:
        files = lessons(stage.lower())
        if args.lesson is not None:
            if not 1 <= args.lesson <= len(files):
                parser.error(f"Choose a lesson from 1 through {len(files)}.")
            files = [files[args.lesson - 1]]
        for path in files:
            current, checks = prepare(path, False)
            print(f"{path.relative_to(ROOT)} · {len(checks)} tagged checks", flush=True)
            total += len(checks)
            if not checks:
                # The initial four learning journals have no separable answer keys.
                continue
            if args.run in ("current", "both"):
                execute(path, current, checks, False)
            if args.run != "current":
                worked, tests = prepare(path, True)
                if args.run in ("worked", "both"):
                    execute(path, worked, tests, True)
    print(f"Checked {total} exercise/check pairs.")


if __name__ == "__main__":
    main()
