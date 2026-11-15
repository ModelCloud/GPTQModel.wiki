#!/usr/bin/env python3
"""Refresh collapsible page contents without modifying prose or code examples."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prose_lines(content):
    """Ignore fenced examples when extracting headings and explicit anchors."""
    fence = None
    for line in content.splitlines():
        match = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if match:
            marker, info = match.groups()
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence) and not info.strip():
                fence = None
            continue
        if fence is None:
            yield line


def headings(content):
    counts = {}
    for line in prose_lines(content):
        match = re.match(r"^(#{1,6}) (.+?)\s*#*$", line)
        if not match:
            continue
        level, title = len(match[1]), match[2]
        plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", title)
        plain = re.sub(r"<[^>]+>", "", plain)
        slug = re.sub(r"[^\w\- ]", "", plain.lower()).replace(" ", "-")
        count = counts.get(slug, 0)
        counts[slug] = count + 1
        yield level, title, slug + (f"-{count}" if count else "")


def anchors(content):
    result = {slug for _, _, slug in headings(content)}
    for line in prose_lines(content):
        result.update(re.findall(r'''<a\b[^>]*\b(?:id|name)=["']([^"']+)["']''', line, re.I))
    return result


def main():
    for path in sorted(ROOT.glob("*.md")):
        if path.stem.startswith("_"):
            continue
        content = path.read_text()
        content = re.sub(r"<!-- navigation:start -->.*?<!-- navigation:end -->\n*", "", content, flags=re.S)
        entries = [f"- [{title}](#{slug})" for level, title, slug in headings(content) if level == 2]
        nav = ["<!-- navigation:start -->"]
        if path.stem != "Home":
            nav += [
                "[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · "
                "[🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)",
                "",
            ]
        nav += [
            "<details>",
            "<summary>On this page</summary>",
            "",
            *entries,
            "",
            "</details>",
            "<!-- navigation:end -->",
        ]
        heading, rest = content.split("\n", 1)
        path.write_text(heading + "\n\n" + "\n".join(nav) + "\n\n" + rest.lstrip())
    print("Refreshed contents and navigation for every content page.")


if __name__ == "__main__":
    main()
