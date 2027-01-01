"""Figure: one verified answer and one withheld draft, quoted from end-to-end run 2.

Every quoted string and score is read from e2e/run2/e2e.jsonl and the indexed
passages, so the figure cannot drift from the logs. Black on white for print.
Usage (from the RepoMind root): .venv/bin/python <this> <source root>
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402

SRC = Path(sys.argv[1])
for style in ("", " Bold", " Italic"):
    font_manager.fontManager.addfont(f"/System/Library/Fonts/Supplemental/Times New Roman{style}.ttf")
plt.rcParams.update({"font.family": "Times New Roman"})

rows = {(r["project"], r["id"]): r for r in map(json.loads, (SRC / "e2e/run2/e2e.jsonl").read_text().splitlines())}
ok = rows[("fastapi/fastapi", "auto-factual-009")]  # cites PR #14777, merged on 4 Feb 2026
bad = rows[("psf/requests", "auto-causal-006")]
assert ok["mode"] == "accepted" and bad["mode"] == "refusal"
chunks = {json.loads(l)["chunk_id"]: json.loads(l)["text"] for l in
          Path("repositories/psf_requests/chunks/chunks.jsonl").read_text().split("\n") if l.strip()}
src_text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", chunks["pr_7290#1"]))
m = re.search(r"Downgrade default CodeQL bundle version to [0-9.]+ due to issues with a small "
              r"percentage of Actions and JavaScript analyses\.", src_text)
assert m, "source sentence not found"


def plain(s):
    return s.replace("`", "")


W = 243.0               # column width in points
PAD = 5.0
SIZE = 7.2
LEAD = 8.9
fp = {"": FontProperties(family="Times New Roman", size=SIZE),
      "b": FontProperties(family="Times New Roman", weight="bold", size=SIZE),
      "i": FontProperties(family="Times New Roman", style="italic", size=SIZE)}


def width(text, style=""):
    return TextPath((0, 0), text, prop=fp[style]).get_extents().width if text else 0.0


def wrap(text, avail, style="", first_indent=0.0):
    words, lines, line = text.split(), [], ""
    limit = avail - first_indent
    for w in words:
        cand = f"{line} {w}".strip()
        if width(cand, style) <= limit:
            line = cand
        else:
            lines.append(line)
            line, limit = w, avail
    lines.append(line)
    return lines


def block(items, avail):
    """items: (label, text, style). Returns rendered lines: (x_offset, label, text, style)."""
    out = []
    for label, text, style in items:
        lw = width(label, "b") + 2.6 if label else 0.0   # label plus one word space
        for k, ln in enumerate(wrap(text, avail, style, lw)):
            out.append((lw if (k == 0 and label) else 0.0, label if k == 0 else "", ln, style))
    return out


inner = W - 2 * PAD - 8
ok_claims = ok["claims"]
panel_a = block([
    ("Question:", plain(ok["question"]), ""),
    ("Answer:", plain(ok["draft"]), "i"),
    ("Citation check:", f"passed; {ok['valid_citations'][0]} is among the six retrieved passages.", ""),
    ("NLI check:", f"sentence 1 entailed ({ok_claims[0]['entailment']:.3f}, citation taken from the end of "
                   f"its line); sentence 2 entailed ({ok_claims[1]['entailment']:.3f}).", ""),
    ("Shown to the user:", "the answer, with a link to PR #14777.", ""),
], inner)
con = next(c for c in bad["claims"] if c["status"] == "contradicted")
panel_b = block([
    ("Question:", plain(bad["question"]), ""),
    ("Draft:", plain(bad["draft"]), "i"),
    ("Cited text:", "\u201c" + m.group(0) + "\u201d", "i"),
    ("NLI check:", f"contradicted ({con['contradiction']:.3f}): the PR downgraded the bundle to 2.24.3.", ""),
    ("Shown to the user:", "a refusal; the draft is never displayed.", ""),
], inner)

title_h = 11.0
hA = title_h + len(panel_a) * LEAD + 3.5
hB = title_h + len(panel_b) * LEAD + 3.5
GAP = 5.0
H = hA + GAP + hB + 2
fig = plt.figure(figsize=(W / 72, H / 72), dpi=600)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


def draw(y0, h, title, lines):
    ax.add_patch(FancyBboxPatch((PAD, y0), W - 2 * PAD, h, boxstyle="round,pad=0,rounding_size=3",
                                fc="#f4f4f4", ec="#333333", lw=0.6))
    ax.text(PAD + 4, y0 + 8.5, title, fontproperties=FontProperties(family="Times New Roman",
            weight="bold", size=7.8), va="baseline")
    y = y0 + title_h + 7.5
    for xoff, label, text, style in lines:
        if label:
            ax.text(PAD + 4, y, label, fontproperties=fp["b"], va="baseline")
        ax.text(PAD + 4 + xoff, y, text, fontproperties=fp[style], va="baseline")
        y += LEAD


draw(1, hA, "(a) A verified answer (FastAPI)", panel_a)
draw(1 + hA + GAP, hB, "(b) A withheld draft (Requests)", panel_b)
out = SRC / "figures/fig3_example.png"
fig.savefig(out, dpi=600, facecolor="white")
print("wrote", out, "height_pt", round(H, 1))
