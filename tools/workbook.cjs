// Use the same layout engine to measure and print. All resources are local.
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const roots = { paths: [path.resolve(__dirname, "../external/print"), __dirname] };
const { chromium } = require(require.resolve("playwright", roots));
const katex = path.dirname(require.resolve("katex", roots));
const url = (name) => pathToFileURL(path.join(katex, name)).href;
const dir = process.argv[2];
const exe = process.env.PRINT_CHROMIUM;

(async () => {
  const browser = await chromium.launch({
    executablePath: exe,
    headless: true,
    args: ["--disable-gpu", "--disable-dev-shm-usage"],
  });
  const page = await browser.newPage({ viewport: { width: 810, height: 1130 }, offline: true });
  await page.route("http**/*", (r) => r.abort());

  await page.goto(pathToFileURL(path.join(dir, "book.html")).href, { waitUntil: "load" });
  await page.addStyleTag({ url: url("katex.min.css") });
  await page.addScriptTag({ url: url("katex.min.js") });
  await page.addScriptTag({ url: url("contrib/auto-render.min.js") });
  await page.emulateMedia({ media: "print" });
  if (process.argv[3] === "--sheet") {
    await page.evaluate(async () => {
      await document.fonts.ready;
      await Promise.all([...document.images].map((im) => im.decode()));
      const sheet = document.querySelector("article");
      const gap =
        sheet.querySelector("footer").getBoundingClientRect().top -
        sheet.querySelector(".copy").getBoundingClientRect().bottom;
      if (gap < 0 || sheet.scrollWidth > sheet.clientWidth)
        throw Error("Check page dimensions, gap " + gap);
      console.log("Page foot space", gap);
    });
    await page.pdf({ path: path.join(dir, "printed.pdf"), format: "A4", printBackground: true });
    await browser.close();
    return;
  }
  const report = await page.evaluate(async () => {
    renderMathInElement(document.body, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false },
        { left: "\\(", right: "\\)", display: false },
        { left: "\\[", right: "\\]", display: true },
      ],
    });
    await document.fonts.ready;
    await Promise.all([...document.images].map((im) => im.decode()));
    const H = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--area"));
    let main = document.querySelector("main"),
      count = 1;
    const result = { pages: [], targets: {}, raw: [], links: [], errors: [] };
    const flag = (c, k) => !!c && c.classList.contains(k);
    const summary = (piece) => piece.innerText.slice(0, 40);
    const header = (name) =>
      '<header><a href="#cover">' +
      document.title.replace(" · ", " &nbsp; / &nbsp; ") +
      "</a><span>" +
      name +
      "</span></header>";
    const footer = (n) =>
      '<footer><div><a href="#cover">Contents</a> &nbsp; &nbsp; <a href="#hints">Hints</a> &nbsp; &nbsp; <a href="#solutions">Worked solutions</a></div><span>' +
      n +
      "</span></footer>";
    for (const sec of document.querySelectorAll("#sources section")) {
      let items = [...sec.children],
        length = items.length;
      const h = items.map((el) => el.getBoundingClientRect().height);
      // cost[i] is the best cost of paginating blocks i..end. A page break
      // strands few lines when it fills the page and keeps the next title
      // together with its explanation. Code, diagrams and maths stay intact.
      const cost = Array(length + 1).fill(Infinity);
      const cut = Array(length + 1).fill(0);
      cost[length] = 0;
      for (let a = length - 1; a >= 0; a--) {
        let height = 0;
        for (let j = a; j < length; j++) {
          height += h[j];
          if (height > H - 0.2) break;
          let last = items[j],
            next = items[j + 1];
          let penalty = 0;
          if (last.dataset.follow === "1" && next)
            penalty +=
              flag(last, "subtitle") || flag(last, "tasktitle") || flag(last, "aside-start")
                ? 5000
                : 95;
          if ((flag(next, "equation") || flag(next, "image")) && !flag(last, "image"))
            penalty += 42;
          if (flag(next, "stub")) penalty += 116;
          if (flag(next, "aside") && !flag(last, "aside-start")) penalty += 24;
          if (flag(last, "prompt")) penalty += 9;
          if (flag(next, "subtitle") || flag(next, "tasktitle")) penalty -= 32;
          if (next && next.querySelector("h2")) penalty -= 24;
          if (flag(next, "aside-start")) penalty -= 18;
          if (flag(last, "stub") || (flag(last, "sample") && next && !flag(next, "sample")))
            penalty -= 8;
          const extra = 160 + ((H - height) / H) ** 2 * (next ? 790 : 350) + penalty;
          if (extra + cost[j + 1] < cost[a]) {
            cost[a] = extra + cost[j + 1];
            cut[a] = j + 1;
          }
        }
      }
      if (!Number.isFinite(cost[0]))
        throw new Error(
          "Oversize near " +
            sec.dataset.name +
            JSON.stringify(
              items.map((p, i) => [i, h[i], summary(p)]).filter((a) => a[1] > H - 0.2),
            ),
        );
      let i = 0;
      while (i < length) {
        let j = cut[i];
        count++;
        let pg = document.createElement("div");
        pg.className = "page";
        pg.dataset.pagenum = count;
        pg.innerHTML = header(sec.dataset.name) + '<div class="body"></div>' + footer(count);
        main.appendChild(pg);
        let body = pg.querySelector(".body");
        const current = items.slice(i, j);
        body.append(...current);
        for (const k of current) if (k.id) result.targets[k.id] = count;
        let last = current.at(-1);
        let ht = last.getBoundingClientRect().bottom - body.getBoundingClientRect().top;
        let avail = H - ht;
        if (ht > H + 0.3) result.errors.push(["vertical", count, ht]);
        if (sec.dataset.key.startsWith("recap")) {
          pg.classList.add("recap");
        } else if (avail > 130 && sec.dataset.key.startsWith("lesson")) {
          let lines = Math.min(7, Math.floor((avail - 57) / 29));
          if (lines >= 2) {
            const notes = document.createElement("div");
            notes.className = "notes";
            notes.innerHTML = "NOTES" + "<p></p>".repeat(lines);
            body.appendChild(notes);
          }
        }
        result.pages.push([
          count,
          sec.dataset.key,
          Math.round(ht),
          summary(items[i]),
          summary(last),
        ]);
        i = j;
      }
    }
    document.querySelector("#sources").remove();
    for (let ref of main.querySelectorAll("[data-page]")) {
      let num = result.targets[ref.dataset.page];
      if (!num) throw new Error(ref.dataset.page + " missing");
      ref.innerText = num;
    }
    for (let link of main.querySelectorAll("a[href]")) {
      if (
        link.hash &&
        link.getAttribute("href").startsWith("#") &&
        !document.getElementById(link.hash.slice(1))
      )
        result.links.push(link.href);
    }
    let cover = document.querySelector("#cover");
    result.coverSpace =
      cover.querySelector("footer").getBoundingClientRect().top -
      cover.querySelector("nav").getBoundingClientRect().bottom;
    result.formulae = document.querySelectorAll(".katex").length;
    result.pictures = document.images.length;
    for (const box of document.querySelectorAll(
      ".piece,.piece pre,.piece .katex-display, table, .body",
    )) {
      if (box.scrollWidth > box.clientWidth + 1 || box.clientWidth > 676)
        result.errors.push([
          box.closest(".page").dataset.pagenum,
          "width",
          box.scrollWidth,
          box.clientWidth,
          summary(box),
        ]);
      if (box.matches(".piece")) {
        const copy = box.cloneNode(true);
        copy.querySelectorAll("pre,code,.katex").forEach((el) => el.remove());
        if (copy.textContent.includes("$") || box.querySelector(".katex-error"))
          result.raw.push(copy.textContent.slice(0, 75));
      }
    }
    return result;
  });
  fs.writeFileSync(path.join(dir, "report.json"), JSON.stringify(report, null, 2));
  console.log(
    "pages",
    report.pages.length + 1,
    "space",
    report.coverSpace,
    "pictures",
    report.pictures,
    "math",
    report.formulae,
    "links",
    report.links.slice(0, 4),
    "raw",
    report.raw.slice(0, 6),
    "errors",
    report.errors.slice(0, 8),
  );

  await page.pdf({
    path: path.join(dir, "printed.pdf"),
    format: "A4",
    printBackground: true,
    preferCSSPageSize: true,
    outline: true,
    tagged: true,
  });
  await browser.close();
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
