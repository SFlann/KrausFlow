"""Offline regressions for GitHub's Markdown-to-MathJax handoff."""

import json
import subprocess
import unittest
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup
from check import PARSER, check_links, check_math, check_structure


def audit(source, html):
    doc = BeautifulSoup(html, "html.parser")
    tokens = PARSER.parse(source)
    errors = []
    check_structure("example.md", source, tokens, doc, errors)
    expressions = list(check_math("example.md", tokens, doc, errors))
    return expressions, errors


class RenderingTests(unittest.TestCase):
    def test_tag_like_subscript(self):
        # This survived GitHub's API response but produced a missing-brace error in the UI.
        _, errors = audit(
            "$$\nP(j_q \\mid j_{<q})\n$$",
            '<math-renderer class="js-display-math">$$P(j_q \\mid j_{&lt;q})$$</math-renderer>',
        )
        self.assertIn("HTML-like TeX", errors[0])

    def test_silent_markdown_escapes(self):
        for source, rendered in [(r"$\|v\|$", "$|v|$"), (r"$\{0,1\}$", "${0,1}$")]:
            with self.subTest(source=source):
                _, errors = audit(source, f"<math-renderer>{rendered}</math-renderer>")
                self.assertIn("changed the equation", errors[0])

    def test_unrendered_display(self):
        _, errors = audit("$$\nx^2\n$$", "<p>$$\nx^2\n$$</p>")
        self.assertTrue(any("unrendered math" in error for error in errors))

    def test_code_and_math(self):
        expressions, errors = audit(
            "Use `$x$` or $x$.\n\n```sh\necho $PWD\n```\n\n```math\nx^2\n```",
            "<code>$x$</code> <math-renderer>$x$</math-renderer><pre>echo $PWD</pre>"
            '<math-renderer class="js-display-math">$$x^2$$</math-renderer>',
        )
        self.assertEqual(errors, [])
        self.assertEqual([eq["math"] for eq in expressions], ["x", "x^2"])

    def test_typesetting_rejects_invalid_tex(self):
        cases = [r"\frac{1}{2}", "x^{", r"\unknowncommand"]
        result = subprocess.run(
            ["node", str(Path(__file__).with_name("typeset.mjs"))],
            input=json.dumps(
                [
                    {"file": "test.md", "line": i, "math": tex, "display": True}
                    for i, tex in enumerate(cases, 1)
                ]
            ),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("test.md:1:", result.stderr)
        self.assertIn("test.md:2:", result.stderr)
        self.assertIn("test.md:3:", result.stderr)

    def test_unclosed_code_fence(self):
        _, errors = audit("```py\nx = 1", "<pre>x = 1</pre>")
        self.assertIn("unclosed code fence", errors[0])

    def test_missing_paths_and_anchors(self):
        doc = BeautifulSoup(
            '<a href="../README.md#lost">Section</a><img src="missing.png" alt="plot">',
            "html.parser",
        )
        errors = []
        check_links(
            "docs/file.md", doc, {"README.md"}, {"README.md": {"real"}}, set(), errors, Counter()
        )
        self.assertIn("missing GitHub heading", errors[0])
        self.assertIn("missing destination", errors[1])

    def test_extra_table_cell(self):
        _, errors = audit(
            "| a | b |\n|---|---|\n| 1 | 2 | 3 |",
            "<table><tbody><tr><td>1</td><td>2</td></tr></tbody></table>",
        )
        self.assertIn("inconsistent source table columns", errors[0])
