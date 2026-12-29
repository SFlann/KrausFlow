"""Compare tracked Markdown with GitHub's HTML at HEAD and typeset the resulting TeX."""

import argparse
import json
import os
import posixpath
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt
from PIL import Image

REPO = "SFlann/KrausFlow"
PARSER = MarkdownIt("commonmark").enable("table")
# Match display blocks before inline expressions. Ignore dollar signs in code spans.
MATH = re.compile(r"\$\$[\s\S]+?\$\$|\$(?:`[^`\n]+`|[^$\n]+)\$")


def github_html(path, revision):
    repo = os.environ.get("GITHUB_REPOSITORY", REPO)
    endpoint = f"repos/{repo}/contents/{quote(path)}?ref={revision}"
    return subprocess.check_output(
        ["gh", "api", "-H", "Accept: application/vnd.github.html+json", endpoint],
        text=True,
        timeout=45,
    )


def equations(tokens):
    for token in tokens:
        if token.type == "fence" and token.info.strip() == "math":
            yield token.map[0] + 1, token.content.strip(), True
        if token.type != "inline":
            continue
        text = re.sub(r"(?<!\$)(`+).+?\1", "", token.content)
        for match in MATH.finditer(text):
            raw = match[0]
            display = raw.startswith("$$")
            body = raw[2:-2] if display else raw[1:-1].removeprefix("`").removesuffix("`")
            yield token.map[0] + 1 + text.count("\n", 0, match.start()), body.strip(), display


def check_math(path, tokens, doc, errors):
    expected = list(equations(tokens))
    rendered = doc.select("math-renderer")
    if len(expected) != len(rendered):
        errors.append(f"{path}: GitHub recognised {len(rendered)} of {len(expected)} equations")
    # A tag-like subscript can survive the REST response but break the browser preview.
    for line, source, _ in expected:
        if re.search(r"<[A-Za-z!/]", source):
            errors.append(f"{path}:{line}: HTML-like TeX, use \\lt or spell out the indices")
    for (line, source, display), node in zip(expected, rendered):
        raw = node.get_text().strip()
        block = "js-display-math" in node.get("class", [])
        delim = "$$" if block else "$"
        actual = raw.removeprefix(delim).removesuffix(delim).strip()
        if display != block or source.split() != actual.split():
            # Missing nodes shift every subsequent pair. Report the first divergence.
            if len(expected) != len(rendered) and display != block:
                errors.append(f"{path}:{line}: missing or misplaced equation {source!r}")
                break
            errors.append(f"{path}:{line}: GitHub changed the equation {source!r} to {actual!r}")
        yield {"file": path, "line": line, "math": actual, "display": block}

    for text in doc.find_all(string=re.compile(r"\$")):
        if text == "$" and text.parent.name == "span":  # GitHub's literal dollar escape
            continue
        if not text.find_parent(["pre", "code", "math-renderer"]):
            errors.append(
                f"{path}: unrendered math or unescaped dollar sign near {text.strip()[:80]!r}"
            )


def check_structure(path, source, tokens, doc, errors):
    headings = [t.tag for t in tokens if t.type == "heading_open"]
    if headings != [h.name for h in doc.select("h1,h2,h3,h4,h5,h6")]:
        errors.append(f"{path}: heading levels differ from the source")
    lines = source.splitlines()
    for token in tokens:
        if token.type == "fence":
            start, stop = token.map
            if stop == start + 1 or not lines[stop - 1].strip().startswith(token.markup):
                errors.append(f"{path}:{start + 1}: unclosed code fence")
    code = [
        t.content.rstrip()
        for t in tokens
        if t.type in ("fence", "code_block") and t.info.strip() != "math"
    ]
    if code != [pre.get_text().rstrip() for pre in doc.select("pre")]:
        errors.append(f"{path}: code blocks differ from the source")
    # Both GFM and Markdown-It can silently discard cells after an extra pipe.
    tables = [t for t in tokens if t.type == "table_open"]
    for table in tables:
        start, stop = table.map
        widths = [
            len(re.split(r"(?<!\\)\|", line.strip().strip("|"))) for line in lines[start:stop]
        ]
        if len(set(widths)) != 1:
            errors.append(f"{path}:{start + 1}: inconsistent source table columns")
    if len(tables) != len(doc.select("table")):
        errors.append(f"{path}: table count differs from the source")
    for table in doc.select("table"):
        widths = {len(row.select("th,td")) for row in table.select("tr")}
        if len(widths) != 1 or not table.select_one("tbody tr"):
            errors.append(f"{path}: missing table rows or inconsistent columns")
    raw_html = "".join(t.content for t in tokens if t.type == "html_block")
    if raw_html.count("<details>") != raw_html.count("</details>"):
        errors.append(f"{path}: unbalanced collapsible sections")
    for detail in doc.select("details"):
        if not detail.find("summary", recursive=False):
            errors.append(f"{path}: missing summary in collapsible section")


def check_links(path, doc, files, anchors, external, errors, counts):
    for node in doc.select("a[href]:not(.anchor), img"):
        image = node.name == "img"
        if not image and node.find("img"):  # GitHub wraps figures in a link to the same file.
            continue
        href = node.get("src" if image else "href", "")
        url = urlsplit(href)
        prefix = f"/{REPO}"
        if url.netloc == "github.com" and (url.path == prefix or url.path.startswith(prefix + "/")):
            target = re.sub(r"^/(?:blob|tree)/main/", "", url.path[len(prefix) :]) or "README.md"
        elif url.scheme or url.netloc:
            if url.scheme in ("https", "http"):
                external.add(href.partition("#")[0])
            continue
        else:
            target = (
                posixpath.normpath(posixpath.join(posixpath.dirname(path), unquote(url.path)))
                if url.path
                else path
            )
        if not href or target not in files:
            errors.append(f"{path}: missing destination {href!r}")
            continue
        if image:
            counts["images"] += 1
            if not node.get("alt", "").strip():
                errors.append(f"{path}: missing alt text for {href}")
            if Path(target).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
                with Image.open(target) as picture:
                    picture.verify()
        else:
            counts["links"] += 1
            if url.fragment and target in anchors:
                counts["anchors"] += 1
                if unquote(url.fragment) not in anchors[target]:
                    errors.append(f"{path}: missing GitHub heading {href}")


def check_url(url):
    # External outages and bot restrictions should not block an otherwise valid change.
    result = subprocess.run(
        [
            "curl",
            "-qfsSIL",
            "--proto",
            "=https,http",
            "--max-time",
            "15",
            "--max-redirs",
            "5",
            "--output",
            os.devnull,
            "--",
            url,
        ],
        check=False,
        capture_output=True,
        text=True,
        env={"PATH": os.environ["PATH"]},
    )
    if result.returncode:
        print(f"::warning::External link check failed for {url} (curl {result.returncode})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--external", action="store_true", help="also probe external links on trusted revisions"
    )
    parser.add_argument("--html-dir", type=Path, help="replay saved GitHub HTML as <path>.html")
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    files = set(
        subprocess.check_output(["git", "ls-files", "-z"]).decode().rstrip("\0").split("\0")
    )
    docs = {}
    for path in sorted(f for f in files if f.lower().endswith(".md")):
        html = (
            (args.html_dir / (path + ".html")).read_text()
            if args.html_dir
            else github_html(path, revision)
        )
        docs[path] = BeautifulSoup(html, "html.parser")
    if not docs:
        sys.exit("No tracked Markdown files found")
    files |= {str(d) for name in files for d in Path(name).parents}
    anchors = {p: {a["href"][1:] for a in doc.select("a.anchor[href]")} for p, doc in docs.items()}
    errors, formulas, external = [], [], set()
    counts = Counter()
    for path, doc in docs.items():
        source = Path(path).read_text(encoding="utf-8")
        tokens = PARSER.parse(source)
        check_structure(path, source, tokens, doc, errors)
        formulas.extend(check_math(path, tokens, doc, errors))
        check_links(path, doc, files, anchors, external, errors, counts)
        counts["tables"] += len(doc.select("table"))
        counts["code blocks"] += len(doc.select("pre"))
    for problem in errors:
        print(problem, file=sys.stderr)
    result = subprocess.run(
        ["node", str(Path(__file__).with_name("typeset.mjs"))],
        text=True,
        input=json.dumps(formulas),
        check=False,
    )
    if errors or result.returncode:
        sys.exit("Markdown or MathJax checks failed")
    summary = ", ".join(f"{count} {label}" for label, count in counts.items())
    print(f"Verified {len(docs)} Markdown files, {len(formulas)} equations, {summary}.")
    if args.external:
        print(f"Checking {len(external)} external URLs (advisory).")
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(check_url, sorted(external)))


if __name__ == "__main__":
    main()
