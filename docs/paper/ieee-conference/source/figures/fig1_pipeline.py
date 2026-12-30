"""Figure 1: RepoMind pipeline, drawn at IEEE single-column width (243 pt).

Every label is taken from config.py / the source files cited in the paper.
Renders figures/fig1_pipeline.svg and a 600-dpi PNG.
"""
import sys
from pathlib import Path

import cairosvg

out = Path(sys.argv[1])
W = 243.0
FONT = "Times New Roman"
INK = "#000000"
parts = []


def text(x, y, s, size=7.0, weight="normal", anchor="middle", style="normal"):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    parts.append(f'<text x="{x:.2f}" y="{y:.2f}" font-family="{FONT}" font-size="{size}" '
                 f'font-weight="{weight}" font-style="{style}" text-anchor="{anchor}" fill="{INK}">{s}</text>')


def box(x, y, w, h, title, lines, dashed=False):
    dash = ' stroke-dasharray="2,1.5"' if dashed else ""
    parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="1.5" '
                 f'fill="#ffffff" stroke="{INK}" stroke-width="0.6"{dash}/>')
    cy = y + 8.6
    text(x + w / 2, cy, title, size=7.2, weight="bold")
    for ln in lines:
        cy += 8.2
        text(x + w / 2, cy, ln, size=6.8)


def arrow(x1, y1, x2, y2):
    parts.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{INK}" '
                 f'stroke-width="0.6" marker-end="url(#ah)"/>')


def poly(points):
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    parts.append(f'<polyline points="{pts}" fill="none" stroke="{INK}" stroke-width="0.6" marker-end="url(#ah)"/>')


lane_w = 114.0
lx, rx = 2.0, W - 2.0 - lane_w
bh, gap = 34.0, 9.0
top = 16.0

# Lane headings
text(lx + lane_w / 2, 9.5, "(a) Indexing, once per repository", size=7.2, weight="bold")
text(rx + lane_w / 2, 9.5, "(b) Answering, per question", size=7.2, weight="bold")

left = [
    ("GitHub REST + GraphQL", ["commits, PRs, reviews,", "issues, releases (date window)"]),
    ("Chunker", ["passages of at most 512 tokens", "+ metadata and link graph"]),
    ("Indexes", ["Qwen3-Embedding-0.6B in Chroma", "+ BM25 keyword index"]),
]
right = [
    ("Hybrid retrieval", ["dense top-30 and BM25 top-30", "fused by RRF (k = 60), keep 40"]),
    ("Rerank", ["BGE-reranker-v2-m3 scores the", "fused top 20 and keeps 6"]),
    ("Cited generation", ["Qwen2.5-7B-Instruct writes", "claims tagged [chunk_id]"]),
    ("Hallucination guard", ["1) citation IDs must resolve;", "2) NLI entailment per claim"]),
    ("Display policy", ["verified answer, source", "excerpts, or refusal"]),
]

ys_l = []
for i, (t, ls) in enumerate(left):
    y = top + i * (bh + gap)
    box(lx, y, lane_w, bh, t, ls)
    ys_l.append(y)
    if i:
        arrow(lx + lane_w / 2, ys_l[i - 1] + bh, lx + lane_w / 2, y - 0.8)

ys_r = []
for i, (t, ls) in enumerate(right):
    y = top + i * (bh + gap)
    box(rx, y, lane_w, bh, t, ls)
    ys_r.append(y)
    if i:
        arrow(rx + lane_w / 2, ys_r[i - 1] + bh, rx + lane_w / 2, y - 0.8)

# Saved index feeds retrieval
mid_x = (lx + lane_w + rx) / 2
poly([(lx + lane_w, ys_l[2] + bh / 2), (mid_x, ys_l[2] + bh / 2), (mid_x, ys_r[0] + bh / 2), (rx - 0.8, ys_r[0] + bh / 2)])

# Question enters at the top of lane (b) is implicit; note under lane (a)
note_y = ys_l[2] + bh + 16
text(lx + lane_w / 2, note_y, "All models run locally through", size=6.6)
text(lx + lane_w / 2, note_y + 8, "Ollama and sentence-transformers;", size=6.6)
text(lx + lane_w / 2, note_y + 16, "no cloud call is needed.", size=6.6)

H = ys_r[-1] + bh + 2.0
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{H:.1f}pt" viewBox="0 0 {W} {H:.1f}">'
       '<defs><marker id="ah" markerWidth="5" markerHeight="5" refX="4.2" refY="2.5" orient="auto" '
       'markerUnits="userSpaceOnUse"><path d="M0,0 L5,2.5 L0,5 z" fill="#000"/></marker></defs>'
       f'<rect width="{W}" height="{H:.1f}" fill="#ffffff"/>' + "".join(parts) + "</svg>")
(out / "fig1_pipeline.svg").write_text(svg)
cairosvg.svg2png(bytestring=svg.encode(), write_to=str(out / "fig1_pipeline.png"), scale=600 / 72)
print("height_pt", round(H, 1))
