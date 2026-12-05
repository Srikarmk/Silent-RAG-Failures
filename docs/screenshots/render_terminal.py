"""Render captured terminal output as an SVG terminal window, for the README.

The screenshots in this folder are real output from a fresh clone (Python 3.14, macOS, empty
caches); this script only draws them. Each input is a text file whose lines starting with
"$ " are shown as typed commands.

    python docs/screenshots/render_terminal.py in.txt out.svg "Title"
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

FONT = 13
LINE = 19
CHAR = 7.85  # advance width of the monospace stack at 13px
PAD_X, PAD_TOP, PAD_BOTTOM, BAR = 20, 18, 18, 34
BG, BAR_BG, INK, MUTED, PROMPT, ALARM = "#0b0e14", "#121722", "#e6e9ef", "#8a93a3", "#6ea8fe", "#ef7676"


def render(lines: list[str], title: str) -> str:
    width = int(PAD_X * 2 + CHAR * max(80, max(len(line) for line in lines)))
    height = BAR + PAD_TOP + LINE * len(lines) + PAD_BOTTOM
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{html.escape(title)}">',
        f'<rect width="{width}" height="{height}" rx="8" fill="{BG}"/>',
        f'<path d="M0 8a8 8 0 0 1 8-8h{width - 16}a8 8 0 0 1 8 8v{BAR - 8}H0z" fill="{BAR_BG}"/>',
        *(f'<circle cx="{18 + 18 * i}" cy="{BAR / 2}" r="5.5" fill="{c}"/>' for i, c in enumerate(["#ef7676", "#e3b25a", "#56c596"])),
        f'<text x="{width / 2}" y="{BAR / 2 + 4.5}" text-anchor="middle" fill="{MUTED}" '
        f'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" font-size="12">{html.escape(title)}</text>',
        f'<g font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="{FONT}" xml:space="preserve">',
    ]
    for i, line in enumerate(lines):
        y = BAR + PAD_TOP + LINE * i + FONT
        if line.startswith("$ "):
            out.append(f'<text x="{PAD_X}" y="{y}"><tspan fill="{PROMPT}">$ </tspan>'
                       f'<tspan fill="{INK}">{html.escape(line[2:])}</tspan></text>')
        else:
            fill = ALARM if "ALARM" in line else MUTED if line.startswith("#") else INK
            out.append(f'<text x="{PAD_X}" y="{y}" fill="{fill}">{html.escape(line)}</text>')
    out += ["</g>", "</svg>"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    src, dst, title = sys.argv[1], sys.argv[2], sys.argv[3]
    Path(dst).write_text(render(Path(src).read_text().rstrip("\n").split("\n"), title))
