"""Multi-head attention figure for the attention chapter's "Multi-head attention" section.

Run from the repository root:

    MPLCONFIGDIR=$TMPDIR/mpl-mha python3 scripts/figures/multi_head_attention.py

The left panel follows Figure 2 (right) of Vaswani et al., "Attention Is All You
Need": linear projections, h parallel scaled dot-product attention layers, concat,
then the output linear layer. The right panel follows the paper's attention-head
visualizations, which show different heads attending to different words.

Deliberate choices a later reader might undo:
- The left panel is standard multi-head attention at the story model's width
  (d = 384, h = 6, d_k = 64), as the section describes it. The story model itself
  shares key-value heads; the Head sharing figure draws that version.
- The right panel's weights come from hand-set scores through softmax. They are
  teaching values, not a trained model's weights, and the panel says so.
- Colors and fonts match 15c-multi-head-attention-split.png in the same chapter.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public/images/llm-fundamentals/15c-multi-head-attention-heads.png"

PLUM = "#8c5c98"
PLUM_LOW = "#efe6f1"
CYAN = "#48cae4"
CYAN_TEXT = "#0077b6"
CYAN_LOW = "#e4f6fb"
LAVENDER = "#e2d6e6"
GRAY_FILL = "#f2f2f2"
GRAY_SLICE = "#d9d9d9"
INK = "#333333"
MUTED = "#767676"

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "mathtext.fontset": "dejavusans"})

D, H_HEADS, D_K = 384, 6, 64
HEAD_COLORS = [PLUM, CYAN] + [GRAY_SLICE] * 4

fig = plt.figure(figsize=(13, 8.45), dpi=185)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1600)
ax.set_ylim(0, 1040)
ax.axis("off")


def box(x, y, w, h, edge=INK, fill=GRAY_FILL, lw=1.8, r=10, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                ec=edge, fc=fill, lw=lw, zorder=z))


def arrow(x0, y0, x1, y1, color=INK, lw=1.8):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14,
                                 color=color, lw=lw, zorder=1, shrinkA=0, shrinkB=0))


def sliced_bar(x, y, w, h, colors, edge=INK):
    n = len(colors)
    for i, c in enumerate(colors):
        ax.add_patch(Rectangle((x + i * w / n, y), w / n, h, fc=c, ec="white", lw=1.2, zorder=2))
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=edge, lw=1.4, zorder=3))


def label(x, y, s, size=11, color=INK, weight="normal", **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    kw.setdefault("zorder", 20)
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, **kw)


# Title
label(800, 1005, "Multi-head attention", size=17, weight="bold")
label(800, 970, "6 heads of width 64, each attending on its own slice", size=11.5, color=MUTED)

# ---------------------------------------------------------------- left panel: the layer
CX = 400  # centre of the left panel
label(CX, 925, "How the layer computes", size=13.5, weight="bold")

# Input
sliced_bar(CX - 170, 60, 340, 34, [LAVENDER] * 6)
label(CX, 40, "token vectors $X$, width 384", size=10.5, color=MUTED)

# Three projections, each followed by its sliced output
proj_x = [CX - 260, CX, CX + 260]
names = [("Q", "W_Q"), ("K", "W_K"), ("V", "W_V")]
for px, (m, w) in zip(proj_x, names):
    arrow(CX, 94, px, 150)
    box(px - 105, 150, 210, 70)
    label(px, 196, f"Linear ${w}$", size=12, weight="bold")
    label(px, 168, "384 × 384", size=10, color=MUTED)
    arrow(px, 220, px, 262)
    sliced_bar(px - 105, 262, 210, 30, HEAD_COLORS)
    label(px - 118, 277, f"${m}$", size=13, ha="right", weight="bold")
label(CX, 340, "each cut into 6 slices of width 64, one slice per head", size=10.5, color=MUTED,
      bbox=dict(fc="white", ec="none", pad=2))

# Stack of h scaled dot-product attention layers (back cards first)
SX, SY, SW, SH = CX - 215, 400, 380, 120
for i in reversed(range(H_HEADS)):
    off = i * 12
    edge = HEAD_COLORS[i] if i < 2 else "#b0b0b0"
    fill = PLUM_LOW if i == 0 else CYAN_LOW if i == 1 else "#fafafa"
    box(SX + off, SY + off, SW, SH, edge=edge, fill=fill, lw=2.0 if i < 2 else 1.4, z=2 + (H_HEADS - i))
label(SX + SW / 2, SY + 82, "Scaled dot-product attention", size=11.5, weight="bold", color=INK)
label(SX + SW / 2, SY + 50, r"head $i$: softmax$(Q_i K_i^{\top}/\sqrt{64} + M)\,V_i$", size=10.5, color=INK)
label(SX + SW / 2, SY + 22, "head 1 in front, heads 2 to 6 behind", size=9.5, color=MUTED)
label(SX + SW + 75, SY + 95, "$h = 6$\nin parallel", size=12, weight="bold", ha="left")
for px in proj_x:
    arrow(px, 292, min(max(px, SX + 20), SX + SW - 20), SY)

# Concat
arrow(CX, SY + SH + 60, CX, 610)
sliced_bar(CX - 210, 610, 420, 34, HEAD_COLORS)
label(CX, 664, "Concat: 6 head outputs × 64 = 384", size=10.5, color=MUTED)

# Output projection and output
arrow(CX, 680, CX, 720)
box(CX - 150, 720, 300, 72)
label(CX, 766, "Linear $W_O$", size=12, weight="bold")
label(CX, 738, "384 × 384, mixes the heads", size=10, color=MUTED)
arrow(CX, 792, CX, 830)
sliced_bar(CX - 170, 830, 340, 34, [LAVENDER] * 6)
label(CX, 884, "attention output, width 384", size=10.5, color=MUTED)

# Divider
ax.plot([790, 790], [40, 930], color="#e0e0e0", lw=1.2)

# ---------------------------------------------------------------- right panel: what two heads read
RX0, RX1 = 815, 1590
RC = (RX0 + RX1) / 2
label(RC, 925, "What two of the heads read for the query “it”", size=13.5, weight="bold")
label(RC, 893, "Illustrative weights, hand-set to show two heads specializing. Not from a trained model.",
      size=10, color=MUTED)

tokens = ["Lily", "set", "her", "scarf", "beside", "the", "lantern", ".", "She", "lit", "it"]
scores = {
    "head 1": [0.0, 0.6, 0.0, 0.0, 0.0, 0.0, 0.4, -1.0, 1.1, 3.3, 1.2],   # the verb
    "head 2": [0.5, 0.0, 0.0, 1.7, 0.2, 0.7, 3.1, -1.0, 0.0, 0.4, 0.3],   # the object
}
cell_w = (RX1 - RX0) / len(tokens)
rows = [("head 1", PLUM, PLUM, "follows the verb", 735), ("head 2", CYAN, CYAN_TEXT, "follows the object", 515)]
for name, color, text_color, role, top in rows:
    s = np.array(scores[name])
    w = np.exp(s - s.max())
    w /= w.sum()
    label(RX0, top + 52, f"{name}", size=12.5, weight="bold", color=text_color, ha="left")
    label(RX0 + 100, top + 52, role, size=11, color=MUTED, ha="left")
    rgb = np.array(matplotlib.colors.to_rgb(color))
    for i, (tok, wi) in enumerate(zip(tokens, w)):
        x = RX0 + i * cell_w
        shade = 1 - (1 - rgb) * min(1.0, wi / w.max())
        ax.add_patch(Rectangle((x + 2, top - 50), cell_w - 4, 70, fc=shade, ec="#cccccc", lw=0.8, zorder=2))
        strong = wi / w.max() > 0.55 and color == PLUM
        label(x + cell_w / 2, top - 2, tok, size=9.5, color="white" if strong else INK,
              weight="bold" if tok in ("it", "lit", "lantern") else "normal")
        label(x + cell_w / 2, top - 32, f"{wi:.0%}", size=9, color="white" if strong else INK if wi > .1 else MUTED)
    assert abs(w.sum() - 1) < 1e-9
    print(name, {t: round(float(v), 3) for t, v in zip(tokens, w)})

# Each head's output slice, and where it goes
label(RC, 360, "Each head mixes the value slices with its own weights:", size=11.5)
label(RC, 330, "head 1's output leans on “lit”, head 2's on “lantern”.", size=11.5)
sliced_bar(RC - 260, 230, 120, 34, [PLUM])
label(RC - 200, 210, "head 1, width 64", size=10, color=MUTED)
sliced_bar(RC - 60, 230, 120, 34, [CYAN])
label(RC, 210, "head 2, width 64", size=10, color=MUTED)
sliced_bar(RC + 140, 230, 120, 34, [GRAY_SLICE] * 4)
label(RC + 200, 210, "heads 3 to 6", size=10, color=MUTED)
label(RC, 150, "Concat places them side by side, so both clues reach $W_O$,", size=11.5)
label(RC, 122, "which can combine them in every output coordinate.", size=11.5)

fig.savefig(OUT, dpi=150, facecolor="white")
print("wrote", OUT.relative_to(ROOT))
