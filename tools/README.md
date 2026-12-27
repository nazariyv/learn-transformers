# Print and check the course

These tools are optional. You can work through the notebooks with the standard environment. Run the following commands from the repository root.

## Make a workbook for your notes

The printer reads the **current saved text and code**. It includes the diagrams stored in the Markdown, puts the hints and solutions in separate appendices and links each exercise to its answers. It skips saved cell outputs. To keep a question in your PDF, write it in a Markdown cell. For the original notebook layout including live plots, use JupyterLab's own print option.

Stage 1 uses your four [recap sheets](../docs/notes/README.md) followed by [the complete backpropagation lesson](../stage1/05_backpropagation.ipynb). The alternative 05 drafts are separate. The other books use the lessons in filename order.

**One-time setup.** The following example uses a shell with `uv`, Node.js and npm. Install the project environment, then install the extra print tools under the ignored `external/` directory. The browser needs its usual system libraries. The reference copies used Lato, DejaVu Sans and DejaVu Sans Mono.

```sh
uv sync
npm install --prefix external/print playwright katex
external/print/node_modules/.bin/playwright install chromium
```

**Print one stage.** Use `3l` for the language track. Add more stage numbers separated by spaces to print several. The temporary `--with` dependency is for assembling and checking PDFs.

```sh
uv run --with pymupdf python tools/workbook.py 3l --out out/revision
```

**Print the full course.** Leave the stages out to make the eight books, the one-page Stage 7 experiment report and a single `Learning_Transformers.pdf` with a clickable course map and bookmarks. The front page gives positions in the complete PDF. Within each book the footer and references use that stage’s page numbers.

```sh
uv run --with pymupdf python tools/workbook.py --out out/full
```

Use a **new output location** for later revisions. The printer refuses to replace an existing PDF. You can specify an existing compatible browser with `PRINT_CHROMIUM`. The renderer uses local KaTeX, blocks remote resources and checks the page dimensions, equations and links. The printer does not run Python cells. It expects the structure of this course, including exercise headings, cell tags, folded answers and embedded PNG figures. If a printed code cell is taller than one page, split it between two cells.

## Check your work

```sh
uv run python tools/check_notebooks.py
uv run python -m unittest discover -s tests -v
```

The first command validates notebook files, figures, relative paths, code syntax and the correspondence of marked exercises and checks. It compiles the answers found in the notebooks. The second tests the shared lab code on CPU, including gradient weighting, held-out groups, sampling, measurement and interrupted training. Neither command downloads training data.

To **execute** a notebook in a fresh Jupyter kernel, use the following options only with notebooks you trust. The checker works in memory and leaves saved notebook cells alone. Code still runs normally, including any of your edits. The first four Stage 1 notebooks are learning journals without separate answer cells. The automated execution route begins at 05.

```sh
uv run python tools/check_notebooks.py 3l --lesson 3 --run current
uv run python tools/check_notebooks.py 7 --lesson 8 --run worked
uv run python tools/check_notebooks.py --run both
```

* `current` runs the saved cells. **Open** records an unfinished exercise. Incorrect answers raise the exercise's error.
* `worked` substitutes the answer in the Markdown after each exercise. Every marked check must pass.
* `both` runs both copies in independent kernels. Use this for an end-to-end check of the course. Stage 2 may fetch Shakespeare and tokenizer data, and the worked GPT notebook trains the small preset. Larger experiments stay switched off in the distributed notebooks.

The scripts read the [active lesson list](course.py). Keep the `exercise` and `check` cell tags if you edit a lesson. [The study guide](../STUDY.md) links to the recommended route.
