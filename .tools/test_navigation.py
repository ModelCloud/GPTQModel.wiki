"""Regression checks for wiki navigation and stable diagram URLs."""

import unittest

from render_diagrams import markdown
from update_navigation import anchors, headings


class NavigationTests(unittest.TestCase):
    def test_fenced_examples_do_not_create_headings_or_anchors(self):
        content = '''# Guide
````python
## Not a section
```
<a id="not-an-anchor"></a>
````
## Real section
'''
        self.assertEqual(list(headings(content)), [(1, "Guide", "guide"), (2, "Real section", "real-section")])
        self.assertEqual(anchors(content), {"guide", "real-section"})

    def test_explicit_aliases_and_duplicate_headings(self):
        content = '''# Guide
<a id="old-section"></a>
## Choose 🧭
## Choose 🧭
<a name='legacy-name'></a>
'''
        self.assertEqual(anchors(content), {"guide", "old-section", "choose-", "choose--1", "legacy-name"})

    def test_tilde_fence_requires_a_matching_close(self):
        content = "~~~text\n## Example\n```\n## Still example\n~~~\n## Visible\n"
        self.assertEqual(list(headings(content)), [(2, "Visible", "visible")])

    def test_page_rename_preserves_existing_asset_url(self):
        diagram = {
            "page": "Packing-Formats-and-Compatibility",
            "asset": "checkpoint-formats-and-compatibility.svg",
            "title": "Formats",
            "subtitle": "Portable layouts",
            "note": "Check compatibility.",
            "lanes": [],
        }
        block = markdown(diagram)
        self.assertIn("/checkpoint-formats-and-compatibility.svg", block)
        self.assertNotIn("/packing-formats-and-compatibility.svg", block)

    def test_default_diagram_asset_still_uses_page_name(self):
        block = markdown({"page": "GPTQ", "title": "GPTQ", "subtitle": "Solve", "note": "Calibrate.", "lanes": []})
        self.assertIn("/gptq.svg", block)


if __name__ == "__main__":
    unittest.main()
