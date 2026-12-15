#!/usr/bin/env python3
"""Quick local check that ASCII extraction works (no GPU / API)."""

from termdraw.parse import extract_ascii_diagram

samples = [
    "<ascii_diagram>\n+--+\n|A |\n+--+\n</ascii_diagram>",
    "Sure:\n```ascii\n+--+\n|B |\n+--+\n```\n",
    "raw\nbox",
]
for s in samples:
    print(repr(extract_ascii_diagram(s)))
