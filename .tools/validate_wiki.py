#!/usr/bin/env python3
"""Check local wiki links, heading anchors, fenced Python examples, and SVG assets."""

import ast
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote, urlsplit

from update_navigation import headings

ROOT = Path(__file__).resolve().parents[1]
PAGES = {p.stem: p for p in ROOT.glob("*.md")}
ANCHORS = {name: {slug for _, _, slug in headings(path.read_text())} for name, path in PAGES.items()}
RAW = "https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/"
errors = []
counts = {"links": 0, "python": 0, "signatures": 0, "svg": 0}


def error(path, message):
    errors.append(f"{path}: {message}")


def is_signature_listing(lines):
    """Accept API signature excerpts, but not malformed executable examples."""
    expanded = []
    for line in lines:
        expanded.append(line)
        if line.endswith(":"):
            expanded.append("    ...")
    try:
        tree = ast.parse("\n".join(expanded))
    except SyntaxError:
        return False
    return bool(tree.body) and all(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and len(node.body) == 1
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and node.body[0].value.value is Ellipsis
        for node in tree.body
    )


for name, path in PAGES.items():
    content = path.read_text()
    prose = []
    fence = None
    language = ""
    code = []
    for number, line in enumerate(content.splitlines(), 1):
        match = re.match(r"^\s*(`{3,}|~{3,})(.*)$", line)
        if match:
            if fence is None:
                fence, language, code = match[1], match[2].strip(), []
            elif match[1][0] == fence[0] and len(match[1]) >= len(fence):
                if language == "python":
                    counts["python"] += 1
                    try:
                        ast.parse("\n".join(code))
                    except SyntaxError as exc:
                        if is_signature_listing(code):
                            counts["signatures"] += 1
                        else:
                            error(path.name, f"Python block ending at line {number}: {exc}")
                fence = None
            continue
        if fence:
            code.append(line)
        else:
            prose.append(line)
    if fence:
        error(path.name, "unclosed code fence")
    for target in re.findall(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", "\n".join(prose)):
        counts["links"] += 1
        if target.startswith(RAW):
            asset = unquote(urlsplit(target[len(RAW) :]).path)
            if not (ROOT / asset).is_file():
                error(path.name, f"missing wiki asset: {asset}")
        elif target.startswith(("http:", "https:", "mailto:")):
            continue
        else:
            parsed = urlsplit(target)
            page = unquote(parsed.path).removesuffix(".md") or name
            if page not in PAGES:
                error(path.name, f"missing page: {target}")
            elif parsed.fragment and unquote(parsed.fragment) not in ANCHORS[page]:
                error(path.name, f"missing anchor: {target}")

ns = {"svg": "http://www.w3.org/2000/svg"}
diagrams = json.loads((ROOT / ".tools/diagrams.json").read_text())
expected = set()
for diagram in diagrams:
    name = diagram["page"]
    expected.add(name.lower() + ".svg")
    if name not in PAGES:
        error("diagrams.json", f"missing diagram page: {name}")
    elif PAGES[name].read_text().count("<!-- workflow:start -->") != 1:
        error(name, "expected exactly one workflow embedding")
for path in sorted((ROOT / "assets/diagrams").glob("*.svg")):
    counts["svg"] += 1
    try:
        svg = ET.parse(path).getroot()
    except ET.ParseError as exc:
        error(path.name, str(exc))
        continue
    if svg.tag != "{http://www.w3.org/2000/svg}svg" or not svg.get("viewBox"):
        error(path.name, "invalid SVG root or missing viewBox")
    if svg.find("svg:title", ns) is None or svg.find("svg:desc", ns) is None:
        error(path.name, "missing accessible title or description")
    for element in svg.iter():
        if element.tag.split("}")[-1] in {"script", "foreignObject", "image"}:
            error(path.name, "unexpected active or external content")
        if any(key.startswith("on") for key in element.attrib):
            error(path.name, "unexpected event handler")
actual = {p.name for p in (ROOT / "assets/diagrams").glob("*.svg")}
if expected != actual:
    error("assets/diagrams", f"unexpected/missing assets: {sorted(expected ^ actual)}")

print(
    f"Checked {len(PAGES)} Markdown files, {counts['links']} links, "
    f"{counts['python']} Python blocks ({counts['signatures']} signature-only excerpts), "
    f"{counts['svg']} SVGs."
)
for issue in errors:
    print(issue)
if errors:
    sys.exit(1)
print("All checks passed.")
