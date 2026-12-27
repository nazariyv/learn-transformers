"""Print the study workbooks from local notebooks. See tools/README.md for setup."""

import argparse
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from html import escape
from importlib import import_module
from pathlib import Path

import nbformat
from bs4 import BeautifulSoup, Tag
from course import ROOT, lessons
from nbconvert.filters.markdown_mistune import IPythonRenderer, MarkdownWithMath
from pygments import highlight
from pygments.formatters.html import HtmlFormatter
from pygments.lexers.python import PythonLexer

pdf = import_module("pymupdf")
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Book:
    title: str
    subtitle: str
    cover: str
    question: str


BOOKS = {
    "1": Book(
        "Training and backpropagation",
        "From the slope of one number to a model of names",
        "fortrace",
        "The model cannot yet tell emma from ella. Every output weight has zero gradient. Which other number could change? Read the four recap sheets, then work through Lesson 05 on paper.",
    ),
    "2": Book(
        "Building a GPT",
        "From the letters of Speak to the next prediction",
        "pieces",
        "The word appears twice with different capitals. What can we share between the two spellings? Follow this example from raw bytes through attention to a trained language model.",
    ),
    "3": Book(
        "Diffusion Transformers",
        "From two ink dots to a handwritten seven",
        "sevens",
        "In each column, a single starting image develops into three versions of a seven. The only change is how strongly the model follows the request. By Lesson 06 you’ll be able to explain the difference.",
    ),
    "3l": Book(
        "Modern language models",
        "From a sentence to a measured training run",
        "phases",
        "The first two panels have identical dot products. By Lesson 02 you can explain why, then use that identity to tell a Transformer about word order.",
    ),
    "4": Book(
        "Scaling experiments",
        "How much model can one budget buy?",
        "isocost",
        "For each curve you can afford one training run. Where would you spend it? The dots are observations from the same text and four different seeds.",
    ),
    "5": Book(
        "Post-training",
        "How can we tell whether a reply improved?",
        "ticket",
        "A reply can be fluent and still sell the wrong number of tickets. Follow the same question through evaluation, fine-tuning, preferences and reward.",
    ),
    "6": Book(
        "Inside a language model",
        "Serving, experts and interpretation",
        "serving",
        "Work backwards from one request. How long does it wait? What can be shared? Which pieces of the network actually make the decision?",
    ),
    "7": Book(
        "Images and video",
        "From compressed images to a captioned scene",
        "captioncover",
        "Keep the initial noise fixed and change one word. Predict which parts of the scene should move. Then build a model you can test that way.",
    ),
}


def markdown(source, attachments=None):
    renderer = IPythonRenderer(
        escape=False, attachments=attachments, exclude_anchor_links=True
    )
    soup = BeautifulSoup(MarkdownWithMath(renderer).render(source), "html.parser")
    for tag in soup.select("script,iframe,style,link,embed,object"):
        tag.decompose()
    for tag in soup.find_all(True):
        for attr in list(tag.attrs):
            if attr.lower().startswith("on"):
                del tag.attrs[attr]
    for a in soup.select("a[href]"):
        href = str(a["href"])
        if href.startswith("https://"):
            continue
        if re.match(r"0[1-9]_.*\.ipynb", href):
            a["href"] = "#lesson" + href[:2]
        else:
            del a["href"]
            a["class"] = ["local"]
    for im in soup.find_all("img"):
        if not im.get("src", "").startswith("data:image/png;base64,"):
            raise ValueError("Use a PNG attachment for each diagram.")
        im.attrs.pop("loading", None)
    return soup


def piece(text, kind="", key="", follow=False):
    target = f'id="{key}"' if key else ""
    return (
        f'<div class="piece {kind}" {target} data-follow="{int(follow)}">{text}</div>'
    )


def section(key, name, items):
    return (
        f'<section data-key="{key}" data-name="{escape(name)}">'
        + "".join(items)
        + "</section>"
    )


def label(title):
    return title.replace("`", "").split(" — ")[-1].split(" · ")[-1]


TASK = re.compile(r"(?:Exercise |Your turn )(\d+(?:\.\d+)?[ab]?) [·—] (.*)")


class Workbook:
    def __init__(self, stage):
        self.stage = stage
        self.parts = []
        self.tasks = {}
        self.solutions = {}
        self.hints = {}
        self.titles = {}
        self.images = {}
        self.recaps = {}
        self.key = ""

    def heading(self, tag):
        body = tag.get_text().strip()
        if tag.name == "h1":
            heading = escape(label(body))
            return piece(
                f'<p class="over">Lesson {self.num}</p><h1>{heading}</h1>',
                "lesson-title",
                self.entry,
                True,
            )
        task = TASK.search(body)
        if body.startswith("One last question ·"):
            task = TASK.search("Your turn 10 · " + body.split("· ")[1])
        if task:
            key, title = task.groups()
            self.key = key.replace(".", "-")
            self.tasks[self.key] = (self.num, title)
            marker = (
                "Your turn" if self.stage == "1" else body[: task.start()] + "Exercise"
            )
            header = f"<h3><span>{marker} {key}</span> &nbsp; {escape(title)}</h3>"
            if self.stage == "1" and self.key in {"1", "2", "3", "8", "10"}:
                hint = (
                    f'<a href="#hint{key}">Hint <i data-page="hint{key}">00</i></a> · '
                    if self.key in {"1", "2", "10"}
                    else ""
                )
                header += f'<div class="references"><span>On paper</span><div>{hint}<a href="#sol{key}">Reasoning <i data-page="sol{key}">00</i></a></div></div>'
            return piece(header, "tasktitle", "task" + self.key, True)
        return piece(str(tag), "subtitle", follow=True)

    def folded(self, tag):
        text = tag.summary.get_text().strip(" ▸")
        tag.summary.decompose()
        is_hint = text == "Hint"
        if not (
            is_hint
            or text.startswith("Worked ")
            or text == "Work it through for this row"
        ):
            self.items.append(
                piece(f"<h4>{escape(text)}</h4>", "aside-start", follow=True)
            )
            self.blocks(tag, " aside")
            return
        key = self.key
        title = escape(self.tasks[key][1])
        back = f'<a class="back" href="#task{key}">Exercise <span data-page="task{key}">00</span></a>'
        header = (
            f'<h3 class="backrow">{key.replace("-", ".")} &nbsp; {title}{back}</h3>'
        )
        body = header + tag.decode_contents().strip()
        if is_hint:
            self.hints[key] = piece(body, "help", "hint" + key)
        else:
            self.solutions[key] = piece(body, "solution", "sol" + key)

    def blocks(self, root, extra=""):
        for tag in list(root.children):
            if not isinstance(tag, Tag):
                continue
            if tag.name in ("h1", "h2", "h3", "h4"):
                self.items.append(self.heading(tag))
            elif tag.name == "details":
                self.folded(tag)
            elif tag.find("img"):
                self.items.append(piece(str(tag), "image"))
            else:
                body = tag.get_text().strip()
                lead = (
                    tag.strong.get_text().split()
                    if tag.name == "p" and tag.strong
                    else []
                )
                special = lead and lead[0].lower().strip(".*") in {
                    "predict",
                    "pitfall",
                    "stop",
                    "your",
                    "check",
                }
                follow = tag.name == "p" and (
                    body.endswith(
                        (
                            "gives",
                            " is",
                            " as",
                            "therefore",
                            "obtain",
                            "density",
                            " are",
                            "rule",
                            "time",
                            "expression",
                        )
                    )
                    or bool(
                        re.search(
                            r"(below|picture|following|underneath|panels)[.]$", body
                        )
                    )
                )
                kind = (
                    "equation"
                    if body.startswith("$$")
                    else "prompt"
                    if special
                    else "prose"
                )
                self.items.append(piece(str(tag), kind + extra, follow=follow))

    def code(self, cell):
        text = highlight(
            cell.source, PythonLexer(), HtmlFormatter(nowrap=True)
        ).rstrip()
        block = f"<pre>{text}</pre>"
        if "exercise" not in cell.metadata.get("tags", []):
            self.items.append(piece(block, "sample"))
        else:
            key = self.key
            refs = f"""<div class="references"><span>Try the calculation</span><div>
            <a href="#hint{key}">Hint <i data-page="hint{key}">00</i></a> ·
            <a href="#sol{key}">Solution <i data-page="sol{key}">00</i></a></div></div>"""
            self.items.append(piece(refs + block, "stub"))

    def read(self, path):
        notebook = nbformat.read(path, as_version=4)
        self.num = path.name[:2]
        self.entry = "lesson" + self.num
        self.items = []
        title = label(notebook.cells[0].source.splitlines()[0].lstrip("# "))
        if self.stage == "1" and int(self.num) < 5:
            self.titles[self.num] = title + " · Recap"
            recap = next((ROOT / "docs" / "notes").glob(self.num + "-*-recap.pdf"))
            self.recaps[self.entry] = recap
            with pdf.open(recap) as document:
                self.items = [
                    piece(
                        '<div style="height:940px"></div>',
                        "filler",
                        self.entry if not i else "",
                    )
                    for i in range(len(document))
                ]
            self.parts.append(section("recap" + self.num, title, self.items))
            return
        self.titles[self.num] = title
        for cell in notebook.cells:
            if cell.cell_type == "markdown":
                attachments = cell.get("attachments", {})
                for name, item in attachments.items():
                    self.images[name.removesuffix(".png")] = item["image/png"]
                self.blocks(markdown(cell.source, attachments))
            elif cell.cell_type == "code":
                self.code(cell)
        self.parts.append(section(self.entry, self.num + " / " + title, self.items))

    def html(self):
        if self.tasks.keys() != self.solutions.keys():
            raise ValueError(
                f"Missing exercise or solution {self.tasks.keys() ^ self.solutions.keys()}"
            )
        info = BOOKS[self.stage]
        contents = []
        for num, title in self.titles.items():
            key = "lesson" + num
            contents.append(
                f'<a href="#{key}"><b>{num}</b><strong>{escape(title)}</strong><em data-page="{key}">00</em></a>'
            )
        parts = self.parts.copy()
        for key, letter, title, body, help_text in [
            (
                "hints",
                "A",
                "Hints",
                self.hints,
                "Try the prediction in the main text first. Each link on the right takes you back to the exercise.",
            ),
            (
                "solutions",
                "B",
                "Worked solutions",
                self.solutions,
                "Read a line, then explain what would change if you removed it. The notebooks contain the checks.",
            ),
        ]:
            contents.append(
                f'<a href="#{key}"><b>{letter}</b><strong>{title}</strong><em data-page="{key}">00</em></a>'
            )
            intro = piece(
                f'<p class="over">Appendix {letter}</p><h1>{title}</h1><p>{help_text}</p>',
                "lesson-title",
                key,
                True,
            )
            parts.append(section(key, f"{letter}  /  {title}", [intro, *body.values()]))
        stage = self.stage.upper()
        number = (
            f"{len(self.titles)} lessons &nbsp; / &nbsp; {len(self.tasks)} exercises"
        )
        if self.recaps:
            number = f"4 recap sheets &nbsp; / &nbsp; {len(self.tasks)} backpropagation exercises"
        cover = f"""<div class="page cover" id="cover">
        <div class="over">Learning Transformers &nbsp; / &nbsp; Stage {stage}</div>
        <h1>{info.title}</h1><h2>{info.subtitle}</h2>
        <div class="hero"><img src="data:image/png;base64,{self.images[info.cover]}" alt="{info.title}"/></div>
        <p>{info.question}</p><div class="over heading">{number}</div>
        <nav>{"".join(contents)}</nav><footer><span>Study workbook</span><span>1</span></footer></div>"""
        content = "".join(parts).replace(
            "A hint and a worked solution open separately.",
            "The hints and worked solutions are in the appendices.",
        )
        return page(
            f"Stage {stage} · {info.title}",
            f'<div id="sources">{content}</div><main>{cover}</main>',
        )

    def bookmarks(self, targets):
        toc = [[1, "Contents", 1]]
        for num, title in self.titles.items():
            start = targets["lesson" + num]
            toc.append([1, num + "  " + title, start])
            if "lesson" + num in self.recaps:
                with pdf.open(self.recaps["lesson" + num]) as note:
                    toc.extend([2, sub, start + p - 1] for _, sub, p in note.get_toc())
            for key, (lesson, name) in self.tasks.items():
                if num == lesson:
                    toc.append(
                        [2, key.replace("-", ".") + "  " + name, targets["task" + key]]
                    )
        for title, prefix, table in [
            ("A  Hints", "hint", self.hints),
            ("B  Worked solutions", "sol", self.solutions),
        ]:
            toc.append(
                [1, title, targets["hints" if prefix == "hint" else "solutions"]]
            )
            for key in table:
                toc.append(
                    [
                        2,
                        key.replace("-", ".") + "  " + self.tasks[key][1],
                        targets[prefix + key],
                    ]
                )
        return toc

    def save(self, folder, dest):
        report = json.loads((folder / "report.json").read_text())
        if (
            any(report[name] for name in ("links", "raw", "errors"))
            or report["coverSpace"] < 0
        ):
            raise ValueError("Layout check failed. Review the renderer messages.")
        targets = {"cover": 1, **report["targets"]}
        doc = pdf.open(folder / "printed.pdf")
        if len(doc) != len(report["pages"]) + 1:
            raise ValueError("Unexpected extra page.")
        for entry, src in self.recaps.items():
            with pdf.open(src) as source:
                for i in range(len(source)):
                    current = doc[targets[entry] - 1 + i]
                    current.show_pdf_page(current.rect, source, i)
        doc.set_toc(self.bookmarks(targets), collapse=1)
        metadata = doc.metadata
        metadata["title"] = f"Stage {self.stage.upper()} · {BOOKS[self.stage].title}"
        metadata["subject"] = (
            f"{len(self.titles)} lessons with {len(self.tasks)} exercises, hints and worked solutions."
        )
        doc.set_metadata(metadata)
        check_links(doc, targets)
        write(doc, dest)


def check_links(doc, targets=None):
    for p in doc:
        for link in p.get_links():
            if "uri" in link and link["uri"].startswith("https://"):
                continue
            if not 0 <= link.get("page", -1) < len(doc):
                raise ValueError(f"Broken link on page {p.number + 1}")
            if targets and link["page"] != targets[link["nameddest"]] - 1:
                raise ValueError(f"Incorrect destination on page {p.number + 1}")


def write(doc, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("xb") as file:
        file.write(doc.tobytes(garbage=3, deflate=True))
    print(f"Wrote {len(doc)} pages to {dest}", flush=True)
    doc.close()


def page(title, body):
    css = (HERE / "workbook.css").read_text()
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <title>{escape(title)}</title><style>{css}</style></head><body>{body}</body></html>"""


def print_file(source, folder, *, sheet=False):
    (folder / "book.html").write_text(source)
    args = ["node", HERE / "workbook.cjs", folder]
    if sheet:
        args.append("--sheet")
    subprocess.run(args, check=True)


def destination(out, stage):
    name = "Diffusion_Transformers" if stage == "3" else "Stage_" + stage.upper()
    return out / ("stage" + stage) / (name + "_Workbook.pdf")


def build(stage, out):
    dest = destination(out, stage)
    if dest.exists():
        raise FileExistsError(f"Use a new --out directory. {dest} already exists.")
    workbook = Workbook(stage)
    for path in lessons(stage):
        workbook.read(path)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        print_file(workbook.html(), folder)
        workbook.save(folder, dest)


def diagram(path, name):
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        if name in cell.get("attachments", {}):
            return "data:image/png;base64," + cell.attachments[name]["image/png"]
    raise KeyError(name)


def sheet(html):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        print_file(html, folder, sheet=True)
        doc = pdf.open(stream=(folder / "printed.pdf").read_bytes(), filetype="pdf")
        if len(doc) != 1:
            raise ValueError("Expected one printed sheet.")
        return doc


def report(out):
    dest = out / "stage7" / "Caption_Experiment.pdf"
    paper = markdown((ROOT / "stage7" / "REPORT.md").read_text())
    panel = diagram(lessons("7")[7], "testpanel.png")
    paper.find_all("p")[-1].decompose()
    caption = paper.select_one("a").parent
    caption.a.unwrap()
    gallery = BeautifulSoup(
        f'<div class="gallery"><img src="{panel}" alt="First eight scenes for each sampler."/></div>',
        "html.parser",
    )
    caption.insert_before(gallery)
    gallery_div = paper.select_one(".gallery")
    gallery_div.append(caption.extract())
    body = f"""<article class="report"><div class="copy"><div class="over">Learning Transformers &nbsp; / &nbsp; Stage 7 &nbsp; / &nbsp; Sample report</div>
    {paper}</div><footer><span>Stage 7 &nbsp; / &nbsp; Lesson 08</span><span>Data and methods in labs/results</span></footer></article>"""
    write(sheet(page("Do four steps need a new model?", body)), dest)
    return dest


def front(starts):
    sections = []
    rows = [
        (
            "Start here",
            [
                ("1", "Which weight can break a tie between two names?"),
                ("2", "What can a Transformer know when it reads Sp?"),
            ],
        ),
        (
            "Images and video",
            [
                ("3", "Turn random numbers into a requested digit."),
                (
                    "7",
                    "Change a caption, generate a scene and evaluate a faster sampler.",
                ),
            ],
        ),
        (
            "Language models",
            [
                ("3l", "Change the Shakespeare GPT one design choice at a time."),
                ("4", "Spend a fixed budget and test your forecast."),
                ("5", "Teach a model to answer a request and check its arithmetic."),
                ("6", "Serve a batch, route tokens or intervene on a feature."),
            ],
        ),
    ]
    for title, parts in rows:
        sections.append(f"<h2>{title}</h2>")
        for stage, question in parts:
            sections.append(f"""<a href="#jump{stage}" id="jump{stage}"><b>{stage.upper()}</b>
            <span><strong>{BOOKS[stage].title}</strong><small>{question}</small></span><em>{starts[stage]}</em></a>""")
    img = diagram(lessons("7")[7], "captioncover.png")
    body = f"""<article class="map"><div class="copy">
    <div class="over">Study workbooks &nbsp; / &nbsp; Course map</div>
    <h1>Learning Transformers</h1>
    <p>Follow the first two stages, then choose a route. The numbers on this page refer to the full book.
    Each stage has its own contents, page numbers, hints and worked solutions.</p>
    {"".join(sections)}
    <div class="task"><img src="{img}" alt="Six starts for each of two captions"/>
      <p><strong>Try this before you read.</strong> Each column reuses the same noise. Can we tell from these pictures alone whether the model reads the nouns in order? Try Stage 7, Lessons 04 and 08.</p></div>
    </div><footer><span>Choose a stage or use the PDF bookmarks.</span><span>Sample report &nbsp; / &nbsp; p. {starts["report"]}</span></footer></article>"""
    return sheet(page("Learning Transformers", body))


def combine(out):
    """Resolve each book's local named links before joining duplicate destinations."""
    sources = {s: destination(out, s) for s in BOOKS}
    sources["report"] = out / "stage7" / "Caption_Experiment.pdf"
    starts = {}
    start = 2
    for stage, source in sources.items():
        starts[stage] = start
        with pdf.open(source) as part:
            start += len(part)
    index = front(starts)
    doc = pdf.open()
    toc = [[1, "Course map", 1]]
    doc.insert_pdf(index, links=False)
    for stage, source in sources.items():
        with pdf.open(source) as part:
            offset = len(doc)
            doc.insert_pdf(part, links=False)
            name = (
                f"Stage {stage.upper()} · {BOOKS[stage].title}"
                if stage in BOOKS
                else "Sample report · Four steps"
            )
            toc.append([1, name, offset + 1])
            toc.extend(
                [level + 1, title, offset + num]
                for level, title, num in part.get_toc()
                if title != "Contents"
            )
            for i, p in enumerate(part):
                target = doc[offset + i]
                for link in p.get_links():
                    if "uri" in link:
                        target.insert_link(
                            {
                                "kind": pdf.LINK_URI,
                                "from": link["from"],
                                "uri": link["uri"],
                            }
                        )
                    else:
                        # Named destinations use PDF's bottom-left coordinate system.
                        # Direct links take top-left page coordinates.
                        pos = link["to"] * part[link["page"]].transformation_matrix
                        target.insert_link(
                            {
                                "kind": pdf.LINK_GOTO,
                                "from": link["from"],
                                "page": offset + link["page"],
                                "to": pdf.Point(0, max(0, pos.y - 30)),
                            }
                        )
            if stage != "report":
                cover = doc[offset]
                cover.insert_text(
                    (480, 46), "Course map", fontsize=9, color=(0, 0.4, 0.38)
                )
                cover.insert_link(
                    {
                        "kind": pdf.LINK_GOTO,
                        "from": pdf.Rect(474, 34, 547, 51),
                        "page": 0,
                        "to": pdf.Point(0, 0),
                    }
                )
    links = index[0].get_links()
    if len(links) != len(BOOKS):
        raise ValueError("Missing link in course map.")
    for link in links:
        dest = starts[link["nameddest"].removeprefix("jump")]
        doc[0].insert_link(
            {
                "kind": pdf.LINK_GOTO,
                "from": link["from"],
                "page": dest - 1,
                "to": pdf.Point(0, 0),
            }
        )
    doc.set_toc(toc, collapse=2)
    doc.set_metadata(
        {
            "title": "Learning Transformers",
            "subject": "Study workbooks, exercises and solutions",
        }
    )
    check_links(doc)
    write(doc, out / "Learning_Transformers.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stages", nargs="*", metavar="STAGE", help="1 2 3 3l 4 5 6 7 (all by default)"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "workbooks")
    args = parser.parse_args()
    stages = [s.lower() for s in args.stages] or list(BOOKS)
    for stage in stages:
        build(stage, args.out)
    if "7" in stages:
        report(args.out)
    if set(stages) == set(BOOKS):
        combine(args.out)


if __name__ == "__main__":
    main()
