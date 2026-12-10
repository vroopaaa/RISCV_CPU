#!/usr/bin/env python3
"""Checks the static site in site/ against itself and against the repo.

  python3 site/tools/check_site.py               every page
  python3 site/tools/check_site.py --only PAGE   one page, while others are unwritten
  python3 site/tools/check_site.py --self-test   proves each rule catches a broken page

Rules: links, external, nav, names, excerpts, facts, timeline, required.
Markup the rules rely on:
  <pre data-src="32I/src/CPU.cpp" data-lines="10-20">  a code excerpt, pinned to REF
  <span data-fact="id">1,735,945</span>                a number listed in facts.json
Exit code 0 when no rule reports a problem, 1 otherwise.
"""

import argparse
import getpass
import html.parser
import json
import os
import posixpath
import re
import subprocess
import sys
import tempfile
import textwrap

TOOLS = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(TOOLS)
REPO = os.path.dirname(SITE)
REF = "8c548b6"          # excerpts, source links and facts are pinned to this commit

PAGES = ["index.html", "about.html", "architecture.html", "cruda.html", "demo.html",
         "timeline.html", "code/index.html", "code/cpu.html", "code/superscalar.html",
         "code/npu.html", "code/gpu.html", "code/tests.html"]

# The main menu, the same on every page.
NAV = [("Home", "index.html"), ("About", "about.html"), ("Architecture", "architecture.html"),
       ("Code", "code/index.html"), ("CRUDA", "cruda.html"), ("Demo", "demo.html"),
       ("Timeline", "timeline.html")]

# Element ids each page must have. Every page task adds its line.
REQUIRED = {
    "index.html": ["choose"],
    "about.html": ["problem", "idea", "diagram", "emulator", "result", "next"],
    "architecture.html": ["slide", "fullscreen"],
    "code/index.html": ["map", "instruction", "parts", "vector"],
    "code/cpu.html": ["what", "state", "stages", "memory", "code", "limits", "tested"],
    "code/superscalar.html": ["what", "window", "figure", "rules", "predictor", "results", "code",
                              "limits", "tested"],
    "code/npu.html": ["what", "tile", "instructions", "output", "tiling", "code", "limits", "tested"],
    "code/gpu.html": ["what", "sm", "divergence", "launch", "figure", "faults", "code", "limits", "tested"],
    "cruda.html": ["what", "rules", "setup", "first-program", "first-network", "legos", "own-kernel",
                   "model", "testing"],
    "code/tests.html": ["approach", "suites", "run"],
    "timeline.html": ["timeline", "dates-note"],
    "demo.html": ["program", "mode", "width", "run", "stop", "output", "cycles", "a0", "registers",
                  "source", "history", "local"],
}

# A cycle count or a speedup written without a source. "16×16" is a size, not a speedup.
NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?×(?!\s?\d)")


VOID = {"meta", "link", "br", "img", "input", "hr", "source", "wbr", "col"}


class Element:
    def __init__(self, tag, attrs, parent):
        self.tag = tag
        self.attrs = attrs
        self.parent = parent
        self.children = []          # Element or str

    def walk(self):
        yield self
        for child in self.children:
            if isinstance(child, Element):
                yield from child.walk()

    def text(self, skip=lambda e: False):
        out = []
        for child in self.children:
            if isinstance(child, str):
                out.append(child)
            elif not skip(child):
                out.append(child.text(skip))
        return "".join(out)


class TreeBuilder(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Element("#root", {}, None)
        self.open = self.root

    def handle_starttag(self, tag, attrs):
        element = Element(tag, {k: v or "" for k, v in attrs}, self.open)
        self.open.children.append(element)
        if tag not in VOID:
            self.open = element

    def handle_startendtag(self, tag, attrs):
        self.open.children.append(Element(tag, {k: v or "" for k, v in attrs}, self.open))

    def handle_endtag(self, tag):
        element = self.open
        while element is not self.root and element.tag != tag:
            element = element.parent
        if element is not self.root:
            self.open = element.parent

    def handle_data(self, data):
        self.open.children.append(data)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def load(site, page):
    """The page as a tree, or None when it isn't written yet."""
    path = os.path.join(site, page)
    if not os.path.isfile(path):
        return None
    builder = TreeBuilder()
    builder.feed(read(path))
    return builder.root


def trees(site, pages):
    for page in pages:
        tree = load(site, page)
        if tree is not None:
            yield page, tree


def published(site, *extensions):
    """Site-relative paths of the files that get published, with these extensions."""
    for folder, dirs, files in os.walk(site):
        if folder == site:
            dirs[:] = [d for d in dirs if d != "tools"]
        for name in sorted(files):
            if name.endswith(extensions) and not name.startswith("."):
                yield posixpath.relpath(posixpath.join(folder, name), site)


def exists_exactly(site, path):
    """Like isfile, but the case must match too: GitHub Pages is case-sensitive."""
    folder = site
    for part in path.split("/"):
        if not os.path.isdir(folder) or part not in os.listdir(folder):
            return False
        folder = os.path.join(folder, part)
    return os.path.isfile(folder)


def is_remote(url):
    return re.match(r"(?:[a-z]+:)?//", url, re.I) is not None


def css_urls(text):
    return [a or b for a, b in re.findall(
        r"""url\(\s*["']?([^"')]+)["']?\s*\)|@import\s+["']([^"']+)["']""", text)]


NOTES = []      # links to pages that aren't written yet, when only some pages are checked


def check_links(site, pages):
    problems = []
    for page, tree in trees(site, pages):
        for element in tree.walk():
            for attr in ("href", "src"):
                url = element.attrs.get(attr)
                if url is None or is_remote(url) or url.startswith(("mailto:", "data:")):
                    continue
                path, _, anchor = url.partition("#")
                if path.startswith("/"):
                    problems.append(f"{page}: {url} starts at the server root, so it breaks on GitHub Pages")
                    continue
                target = posixpath.normpath(posixpath.join(posixpath.dirname(page), path)) if path else page
                if not exists_exactly(site, target):
                    if target in PAGES and target not in pages:
                        NOTES.append(f"{page}: {target} is not written yet")
                    else:
                        problems.append(f"{page}: {url} does not exist")
                elif anchor and target.endswith(".html"):
                    ids = [e.attrs.get("id") for e in load(site, target).walk()]
                    if anchor not in ids:
                        problems.append(f"{page}: {url} has no such anchor")
    for path in published(site, ".css"):
        for url in css_urls(read(os.path.join(site, path))):
            if is_remote(url) or url.startswith("data:"):
                continue
            target = posixpath.normpath(posixpath.join(posixpath.dirname(path), url))
            if not exists_exactly(site, target):
                problems.append(f"{path}: {url} does not exist")
    return problems


def check_external(site, pages):
    problems = []
    for page, tree in trees(site, pages):
        for element in tree.walk():
            loads = [element.attrs.get("src", "")] + css_urls(element.attrs.get("style", ""))
            if element.tag == "link":
                loads.append(element.attrs.get("href", ""))
            if element.tag == "style":
                loads += css_urls(element.text())
            for url in loads:
                if is_remote(url):
                    problems.append(f"{page}: loads {url} from another server")
    for path in published(site, ".css"):
        for url in css_urls(read(os.path.join(site, path))):
            if is_remote(url):
                problems.append(f"{path}: loads {url} from another server")
    return problems


def check_nav(site, pages):
    problems = []
    for page, tree in trees(site, pages):
        navs = [e for e in tree.walk() if e.tag == "nav" and e.attrs.get("aria-label") == "Main"]
        if len(navs) != 1:
            problems.append(f"{page}: needs exactly one main menu, has {len(navs)}")
            continue
        items, current = [], []
        for link in navs[0].walk():
            if link.tag == "a":
                target = posixpath.normpath(posixpath.join(posixpath.dirname(page), link.attrs.get("href", "")))
                items.append((link.text().strip(), target))
                if "aria-current" in link.attrs:
                    current.append((target, link.attrs["aria-current"]))
        if items != NAV:
            problems.append(f"{page}: the main menu differs from NAV")
        # A part page such as code/cpu.html marks its section ("true"), not itself.
        in_code = page.startswith("code/") and page != "code/index.html"
        want = [("code/index.html", "true")] if in_code else [(page, "page")]
        if current != want:
            problems.append(f"{page}: the menu should mark {want[0][0]} as current, it marks {current or 'nothing'}")
    return problems


def check_names(site, pages):
    words = sorted(author_words())
    problems = []
    for path in published(site, ".html", ".css", ".js", ".json", ".svg", ".txt", ".c"):
        # Embedded binaries are long base64 runs; a name can appear there by chance.
        text = re.sub(r"[A-Za-z0-9+/=]{200,}", "", read(os.path.join(site, path))).lower()
        for word in words:
            if word in text:
                problems.append(f"{path}: contains the name {word!r}")
    return problems


def check_excerpts(site, pages):
    problems = []
    for page, tree in trees(site, pages):
        for element in tree.walk():
            if "data-src" not in element.attrs:
                continue
            path, lines = element.attrs["data-src"], element.attrs.get("data-lines", "")
            try:
                code = textwrap.dedent("\n".join(source_lines(path, lines)))
            except (subprocess.CalledProcessError, ValueError):
                problems.append(f"{page}: can't read {path} lines {lines!r} at {REF}")
                continue
            if element.text().strip("\n") != code.strip("\n"):
                problems.append(f"{page}: the excerpt of {path}:{lines} differs from the code")
    return problems


def source_text(source):
    """A measurement file from the working tree, or any other repo file at REF."""
    if source.startswith("site/tools/measured/"):
        return read(os.path.join(REPO, source))
    return subprocess.run(["git", "-C", REPO, "show", f"{REF}:{source}"],
                          capture_output=True, text=True, check=True).stdout


def check_facts(site, pages):
    problems = []
    facts = json.loads(read(os.path.join(site, "tools", "facts.json")))
    for name, fact in facts.items():
        try:
            found = fact["contains"] in source_text(fact["source"])
        except (subprocess.CalledProcessError, OSError):
            found = False
        if not found:
            problems.append(f"facts.json: {fact['contains']!r} ({name}) is not in {fact['source']}")
    for page, tree in trees(site, pages):
        for element in tree.walk():
            name = element.attrs.get("data-fact")
            if name is None:
                continue
            if name not in facts:
                problems.append(f"{page}: {name} is not in facts.json")
            elif element.text().strip() != facts[name]["value"]:
                problems.append(f"{page}: {name} shows {element.text().strip()!r}, "
                                f"facts.json has {facts[name]['value']!r}")
        prose = tree.text(skip=lambda e: e.tag in ("pre", "script", "style") or "data-fact" in e.attrs)
        for number in NUMBER.findall(prose):
            problems.append(f"{page}: {number} has no source (use data-fact)")
    return problems


def check_timeline(site, pages):
    """Every <li data-commit> names a real commit whose date is the one shown."""
    problems = []
    for page, tree in trees(site, pages):
        for element in tree.walk():
            commit = element.attrs.get("data-commit")
            if commit is None:
                continue
            log = subprocess.run(["git", "-C", REPO, "show", "-s", "--format=%ad", "--date=short", commit],
                                 capture_output=True, text=True)
            shown = [e.attrs.get("datetime") for e in element.walk() if e.tag == "time"]
            if log.returncode != 0:
                problems.append(f"{page}: there is no commit {commit}")
            elif shown != [log.stdout.strip()]:
                problems.append(f"{page}: {commit} is from {log.stdout.strip()}, the page says {shown}")
    return problems


def check_required(site, pages):
    problems = []
    for page in pages:
        tree = load(site, page)
        if tree is None:
            problems.append(f"{page}: missing")
            continue
        elements = list(tree.walk())
        ids = [e.attrs["id"] for e in elements if "id" in e.attrs]
        for wanted in REQUIRED.get(page, []):
            if wanted not in ids:
                problems.append(f"{page}: no element with id {wanted!r}")
        for repeated in sorted({i for i in ids if ids.count(i) > 1}):
            problems.append(f"{page}: id {repeated!r} is used more than once")
        headings = sum(e.tag == "h1" for e in elements)
        if headings != 1:
            problems.append(f"{page}: has {headings} h1 headings, needs 1")
        if not any(e.tag == "title" and e.text().strip() for e in elements):
            problems.append(f"{page}: no title")
        if not any(e.tag == "meta" and e.attrs.get("name") == "description" and e.attrs.get("content")
                   for e in elements):
            problems.append(f"{page}: no description")
        if not any(e.tag == "html" and e.attrs.get("lang") for e in elements):
            problems.append(f"{page}: no language")
    return problems


RULES = [check_links, check_external, check_nav, check_names, check_excerpts,
         check_facts, check_timeline, check_required]


# --------------------------------------------------------------------------
# Self-test: a small correct site, then one break per case.
# --------------------------------------------------------------------------

GOOD_CODE = ("32I/src/Workforce.cpp", "12-14")


def good_site(folder):
    """Writes a two-page site that passes every rule."""
    nav = "".join(f'<li><a href="{p}"{" aria-current=page" if p == "index.html" else ""}>{n}</a></li>'
                  for n, p in NAV)
    body = "\n".join(source_lines(*GOOD_CODE))
    for ch, esc in (("&", "&amp;"), ("<", "&lt;"), (">", "&gt;")):
        body = body.replace(ch, esc)
    index = f"""<!DOCTYPE html><html lang="en"><head><title>T</title>
<meta name="description" content="d"><link rel="stylesheet" href="assets/site.css"></head><body>
<nav aria-label="Main"><ul>{nav}</ul></nav><h1>T</h1><section id="choose">
<a href="about.html#idea">about</a> <a href="https://example.org/">out</a>
<span data-fact="cycles">1,735,945</span> a 16×16 tile
<ol><li data-commit="44b0644"><time datetime="2026-08-30">30 August</time></li></ol></section>
<pre data-src="{GOOD_CODE[0]}" data-lines="{GOOD_CODE[1]}">{body}</pre></body></html>"""
    about = index.replace(' aria-current=page', '').replace('<a href="about.html">', '<a href="about.html" aria-current=page>')
    about = about.replace('id="choose"', 'id="idea"')
    files = {"index.html": index, "about.html": about, "assets/site.css": "body{color:#000}",
             "tools/facts.json": json.dumps({"cycles": {
                 "value": "1,735,945", "contains": "1,735,945",
                 "source": "CRUDA/models/sparse_vit_det/report/vit_results.md"}})}
    for _, page in NAV[2:]:
        files[page] = None
    for path, text in files.items():
        if text is not None:
            write(os.path.join(folder, path), text)


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# (rule that must report it, what is broken, file, old text, new text)
BREAKS = [
    ("check_links", "link to a missing file", "index.html", "about.html#idea", "abuot.html#idea"),
    ("check_links", "link to a missing anchor", "index.html", "about.html#idea", "about.html#ideas"),
    ("check_links", "link with the wrong case", "index.html", "about.html#idea", "About.html#idea"),
    ("check_links", "link to a folder", "index.html", "about.html#idea", "assets/"),
    ("check_links", "link from the server root", "index.html", "about.html#idea", "/about.html"),
    ("check_links", "missing file in the CSS", "assets/site.css", "color:#000", "background:url(no.png)"),
    ("check_external", "script from another server", "index.html", "<h1>",
     '<script src="https://cdn.example.org/a.js"></script><h1>'),
    ("check_external", "font from another server", "assets/site.css", "body{color:#000}",
     "@import 'https://fonts.example.org/x.css';"),
    ("check_nav", "menu item renamed", "index.html", ">Timeline<", ">History<"),
    ("check_nav", "wrong page marked as current", "about.html",
     '<a href="about.html" aria-current=page>', '<a href="about.html">'),
    ("check_names", "an author's name", "index.html", "<h1>T", "<h1>T by @NAME@"),
    ("check_names", "the name in a stylesheet", "assets/site.css", "body", "/* @NAME@ */body"),
    ("check_excerpts", "excerpt differs from the code", "index.html", "Workforce::Workforce", "Workforce::Workfarce"),
    ("check_excerpts", "excerpt from a missing file", "index.html", GOOD_CODE[0], "32I/src/Nothing.cpp"),
    ("check_facts", "number differs from facts.json", "index.html", ">1,735,945<", ">1,735,946<"),
    ("check_facts", "number without a source", "index.html", "a 16×16 tile", "a 16×16 tile, 1869× faster"),
    ("check_facts", "source does not contain the number", "tools/facts.json",
     '"contains": "1,735,945"', '"contains": "1,735,9450"'),
    ("check_timeline", "commit that doesn't exist", "index.html", "44b0644", "44b0645"),
    ("check_timeline", "wrong date", "index.html", "2026-08-30", "2026-08-31"),
    ("check_required", "required section missing", "index.html", 'id="choose"', 'id="chose"'),
    ("check_required", "two h1 headings", "index.html", "<h1>T</h1>", "<h1>T</h1><h1>U</h1>"),
    ("check_required", "no language", "index.html", ' lang="en"', ""),
]


def self_test():
    name = sorted(author_words(), key=len)[-1]
    pages = ["index.html", "about.html"]
    REQUIRED.clear()                    # the small site has its own sections
    REQUIRED["index.html"] = ["choose"]
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, "good")
        good_site(base)
        clean = [p for rule in RULES for p in rule(base, pages)]
        if clean:
            failed += 1
            print("FAIL the correct site is reported:", *clean, sep="\n       ")
        caught = set()
        for i, (want, what, path, old, new) in enumerate(BREAKS):
            folder = os.path.join(tmp, str(i))
            good_site(folder)
            with open(os.path.join(folder, path), encoding="utf-8") as f:
                text = f.read()
            if old not in text:
                raise SystemExit(f"self-test is broken: {old!r} is not in {path}")
            write(os.path.join(folder, path), text.replace(old, new.replace("@NAME@", name), 1))
            got = [rule.__name__ for rule in RULES if rule(folder, pages)]
            if got == [want]:
                caught.add(want)
            else:
                failed += 1
                print(f"FAIL {what}: expected only {want}, got {got or 'nothing'}")
    bad_rules = {b[0] for b in BREAKS} - caught
    print(f"{len(RULES) - len(bad_rules)}/{len(RULES)} rules catch a broken page "
          f"({len(BREAKS)} cases, {failed} failed)")
    return 1 if failed else 0


def source_lines(path, lines):
    first, last = (int(n) for n in lines.split("-"))
    text = subprocess.run(["git", "-C", REPO, "show", f"{REF}:{path}"],
                          capture_output=True, text=True, check=True).stdout
    return text.split("\n")[first - 1:last]


def author_words():
    """Words that must not appear on the site: commit authors, this account, names.txt."""
    words = set()
    log = subprocess.run(["git", "-C", REPO, "log", "--all", "--format=%an"],
                         capture_output=True, text=True, check=True).stdout
    extra = os.path.join(TOOLS, "names.txt")
    if os.path.exists(extra):
        with open(extra, encoding="utf-8") as f:
            log += f.read()
    for word in re.findall(r"[^\W\d_]{4,}", log + "\n" + getpass.getuser()):
        words.add(word.lower())
    return words


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", metavar="PAGE", help="check one page; links to unwritten pages are only noted")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.only and args.only not in PAGES:
        ap.error(f"{args.only} is not one of: {', '.join(PAGES)}")
    pages = [args.only] if args.only else PAGES
    problems = [p for rule in RULES for p in rule(SITE, pages)]
    for note in dict.fromkeys(NOTES):
        print("note:", note)
    for problem in problems:
        print(problem)
    print(f"{len(pages)} page(s), {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
