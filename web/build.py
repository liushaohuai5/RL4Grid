"""Build a static offline-capable manual from an explicit list of public pages."""
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from bs4 import BeautifulSoup
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from latex2mathml.converter import convert
import markdown
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
DEST = ROOT / "site"
SECTIONS = {
    "Getting started": [
        ("index", "Overview", "home"),
        ("quickstart", "Quickstart", "terminal"),
        ("policy", "Your first policy", "branch"),
    ],
    "Simulator": [
        ("contract", "Environment API", "code"),
        ("rewards", "Rewards & metrics", "gauge"),
        ("physics", "Power flow & commitment", "bolt"),
        ("reserves", "Reserve delivery", "shield"),
    ],
    "Research": [
        ("datasets", "Portable datasets", "db"),
        ("validation", "Benchmark checks", "check"),
        ("data", "Data sources & licenses", "book"),
    ],
}
PAGES = [(key, label, group) for group, rows in SECTIONS.items() for key, label, _ in rows]
REPO = "https://github.com/liushaohuai5/RL4Grid"


def render_markdown(key):
    text = (ROOT / "docs" / (key + ".md")).read_text(encoding="utf8")
    equations = []

    def placeholder(m):
        equations.append(m[1])
        return f'<div class="equation">{len(equations)-1}</div>'

    text = re.sub(r"(?ms)^\$\$\n(.*?)\n\$\$$", placeholder, text)
    doc = BeautifulSoup(markdown.markdown(text, extensions=["tables", "fenced_code", "toc"]), "html.parser")
    title = doc.h1.get_text()
    doc.h1.decompose()
    doc.p["class"] = "lead"
    toc = [(h["id"], h.get_text()) for h in doc.select("h2")]
    entries = []
    for h in [doc.p] + doc.select("h2"):
        heading = h.get_text() if h.name == "h2" else title
        body = [h.get_text()] if h.name == "p" else []
        fields = []
        for sibling in h.next_siblings:
            if sibling.name == "h2":
                break
            if sibling.name == "table":
                for name in sibling.select("td:first-child"):
                    fields.extend(name.get_text().lower().split(", "))
            body.append(sibling.get_text(" ", strip=True))
        entries.append([key + ".html" + ("#" + h["id"] if h.has_attr("id") else ""),
                        title, heading, " ".join(" ".join(body).split()), fields])
    for el in doc.select(".equation"):
        index = int(el.get_text())
        el.clear()
        el.append(BeautifulSoup(convert(equations[index], display="block"), "html.parser"))
    for link in doc.select("a[href]"):
        link["href"] = re.sub(r"^([a-z]+)\.md(?=#|$)", r"\1.html", link["href"])
    for table in doc.select("table"):
        table.wrap(doc.new_tag("div", attrs={"class": "table-wrap"}))
    for pre in doc.select("pre"):
        code = pre.code
        lang = code.get("class", ["language-text"])[0].removeprefix("language-")
        content = highlight(code.get_text(), get_lexer_by_name(lang), HtmlFormatter(nowrap=True))
        code.clear()
        code.extend(BeautifulSoup("<pre>" + content + "</pre>", "html.parser").pre.contents[:])
        pre["data-language"] = lang
    return title, str(doc), toc, entries


def build(out):
    env = Environment(loader=FileSystemLoader(WEB), autoescape=True, undefined=StrictUndefined)
    template = env.get_template("page.html")
    search, pages = [], {}
    for i, (key, label, group) in enumerate(PAGES):
        title, content, toc, entries = render_markdown(key)
        search.extend(entries)
        html = template.render(key=key, title=title, group=group, label=label, repo=REPO,
                               content=content, sections=SECTIONS, toc=toc,
                               prev=PAGES[i-1] if i else None, next=PAGES[i+1] if i+1<len(PAGES) else None)
        name = key + ".html"
        pages[name] = BeautifulSoup(html, "html.parser")
        source = (ROOT / "docs" / (key + ".md")).read_text(encoding="utf8")
        examples = re.findall(r"```\w+\n(.*?)```", source, re.S)
        if [c.get_text() for c in pages[name].select("pre code")] != examples:
            raise ValueError(f"Rendered example differs from source in {name}")
        (out / name).write_text(html, encoding="utf8")
    for name, page in pages.items():
        for link in page.select("a[href]"):
            href = link["href"]
            if href.startswith("https://"):
                continue
            path, _, anchor = href.partition("#")
            target = pages.get(path or name)
            if target is None or (anchor and not target.find(id=anchor)):
                raise ValueError(f"Broken link {name} -> {href}")
    (out / "search.js").write_text("window.gridIndex=" + json.dumps(search) + ";\n", encoding="utf8")
    for name in ("site.css", "site.js", "logo.svg"):
        shutil.copyfile(WEB / name, out / name)
    (out / ".nojekyll").touch()
    print(f"Checked {len(pages)} pages and indexed {len(search)} sections.")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        build(Path(tmp))
        DEST.mkdir(exist_ok=True)
        expected = {f.name for f in Path(tmp).iterdir()}
        if DEST.is_symlink() or any(
            not f.is_file() or f.is_symlink() or f.name not in expected for f in DEST.iterdir()
        ):
            raise ValueError(f"Check unexpected files in {DEST} before rebuilding")
        shutil.copytree(tmp, DEST, dirs_exist_ok=True)
