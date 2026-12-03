"""Draw the example story model architecture in the site's palette.

Run from the repository root:

    uv run --with matplotlib --with fonttools --with brotli \
        python scripts/figures/story_model_architecture.py

Colors follow the light theme in src/styles/custom.css, and text uses the
site's Inter font, read from node_modules/@fontsource-variable/inter.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public/images/llm-fundamentals/15-story-model-architecture.png"
INTER = ROOT / "node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2"

# Light-theme tokens from custom.css.
ACCENT = "#326657"
ACCENT_HIGH = "#234d40"
ACCENT_LOW = "#e4eee8"
TEXT = "#1d2026"
GRAY_2 = "#4a4f59"
GRAY_3 = "#6b717c"
GRAY_4 = "#9aa0aa"
HAIRLINE = "#d7dbe1"
GRAY_6 = "#f1f3f6"
GRAY_7 = "#f8f9fb"
WHITE = "#ffffff"

W, H = 1340, 1500
TYPE_SCALE = 1.6  # sizes below are relative; this sets the drawn size


def load_inter() -> str:
    """Make static Inter instances that matplotlib can read and register them."""
    tmp = Path(tempfile.mkdtemp())
    for weight in (400, 600):
        font = TTFont(INTER)
        font.flavor = None
        static = instantiateVariableFont(font, {"wght": weight})
        static["name"].setName(f"Inter Static {weight}", 4, 3, 1, 0x409)
        path = tmp / f"inter-{weight}.ttf"
        static.save(path)
        font_manager.fontManager.addfont(str(path))
    return font_manager.FontProperties(fname=str(tmp / "inter-400.ttf")).get_name()


# The latin subset has no arrow glyph, so fall back to DejaVu Sans for it.
FAMILY = [load_inter(), "DejaVu Sans"]


def y(top: float) -> float:
    """Convert a distance from the top edge into plot coordinates."""
    return H - top


def text(x, top, s, size, color=TEXT, weight=400, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    ax.text(x, y(top), s, fontsize=size * TYPE_SCALE, color=color, family=FAMILY,
            fontweight=weight, **kw)


def box(x0, top, x1, bottom, edge, fill, lw=2.2, radius=14, dashed=False):
    ax.add_patch(FancyBboxPatch(
        (x0, y(bottom)), x1 - x0, bottom - top,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=lw, edgecolor=edge, facecolor=fill,
        linestyle="--" if dashed else "-", zorder=2,
    ))


def arrow(points, color, lw=2.4, head=True, zorder=3):
    pts = [(px, y(pt)) for px, pt in points]
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw,
                solid_capstyle="butt", zorder=zorder)
    ax.add_patch(FancyArrowPatch(
        pts[-2], pts[-1], arrowstyle="-|>,head_length=9,head_width=5" if head else "-",
        color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=zorder,
        mutation_scale=1.2,
    ))


def plus(cx, top, color):
    ax.add_patch(Circle((cx, y(top)), 20, facecolor=WHITE, edgecolor=color,
                        lw=2.4, zorder=4))
    ax.plot([cx - 10, cx + 10], [y(top)] * 2, color=color, lw=2.4, zorder=5)
    ax.plot([cx, cx], [y(top) - 10, y(top) + 10], color=color, lw=2.4, zorder=5)


fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
fig.patch.set_facecolor(WHITE)

CX = 646  # residual stream column
L, R = 266, 1026  # main box edges

# Title.
text(W / 2, 54, "Example story model architecture", 23, weight=600)
text(W / 2, 114, "11.0 million parameters  ·  512-token context", 13, color=GRAY_3)

# Output head.
box(L, 160, R, 290, ACCENT, ACCENT_LOW)
text(CX, 203, "Vocabulary projection", 15, weight=600)
text(CX, 250, "4,096 next-token scores per position", 12.5, color=ACCENT_HIGH)
arrow([(CX, 350), (CX, 294)], ACCENT)

box(L, 350, R, 422, ACCENT, WHITE)
text(CX, 386, "Final RMSNorm", 15, weight=600)

# Decoder block.
box(236, 462, 1272, 990, HAIRLINE, GRAY_7, lw=1.6, radius=18)
text(276, 512, "Decoder block", 16, color=TEXT, weight=600, ha="left")
ax.add_patch(FancyBboxPatch((276, y(600)), 92, 46,
                            boxstyle="round,pad=0,rounding_size=10",
                            facecolor=ACCENT, edgecolor="none", zorder=2))
text(322, 577, "×6", 14, color=WHITE, weight=600)
text(276, 722, "Residual stream", 12.5, color=GRAY_2, ha="left")
text(276, 756, "384-dimensional", 12.5, color=GRAY_3, ha="left")
text(276, 788, "vector per token", 12.5, color=GRAY_3, ha="left")

P1, P2 = 492, 740  # the two residual additions
SUB_L, SUB_R, SUB_C = 738, 1242, 990

# Feed-forward sublayer.
box(SUB_L, 528, SUB_R, 650, GRAY_4, WHITE)
text(SUB_C, 566, "RMSNorm → SwiGLU", 14.5, weight=600)
text(SUB_C, 612, "384 → 1,024 → 384", 12.5, color=GRAY_2)
arrow([(CX, 590), (SUB_L - 4, 590)], GRAY_3, lw=2)
arrow([(SUB_C, 528), (SUB_C, P1), (CX + 24, P1)], GRAY_3, lw=2)

# Attention sublayer.
box(SUB_L, 776, SUB_R, 950, GRAY_4, WHITE)
text(SUB_C, 816, "RMSNorm → Attention", 14.5, weight=600)
text(SUB_C, 866, "6 query heads share 2 KV heads", 12.5, color=GRAY_2)
text(SUB_C, 898, "Causal mask · RoPE on Q and K", 12.5, color=GRAY_2)
arrow([(CX, 862), (SUB_L - 4, 862)], GRAY_3, lw=2)
arrow([(SUB_C, 776), (SUB_C, P2), (CX + 24, P2)], GRAY_3, lw=2)

# Residual stream.
arrow([(CX, 1034), (CX, P2 + 24)], ACCENT, lw=3.2)
arrow([(CX, P2 - 20), (CX, P1 + 24)], ACCENT, lw=3.2)
arrow([(CX, P1 - 20), (CX, 426)], ACCENT, lw=3.2)
plus(CX, P1, ACCENT)
plus(CX, P2, ACCENT)

# Input side.
box(L, 1034, R, 1160, ACCENT, ACCENT_LOW)
text(CX, 1076, "Token embedding", 15, weight=600)
text(CX, 1122, "384-dimensional vector per token", 12.5, color=ACCENT_HIGH)
arrow([(CX, 1212), (CX, 1164)], GRAY_3)

box(L, 1212, R, 1334, GRAY_4, GRAY_6)
text(CX, 1252, "Byte-level BPE tokenizer", 15, weight=600)
text(CX, 1298, "Prompt text becomes token IDs", 12.5, color=GRAY_2)
arrow([(CX, 1380), (CX, 1338)], GRAY_3)

box(386, 1380, 906, 1448, GRAY_4, WHITE)
text(CX, 1414, "“One day”", 15, weight=600)

# Shared weights between the embedding and the output head.
SX = 128
ax.plot([L, SX, SX, L], [y(225), y(225), y(1097), y(1097)], color=ACCENT,
        lw=2, ls=(0, (5, 4)), zorder=1)
ax.add_patch(FancyBboxPatch((SX - 18, y(780)), 36, 240,
                            boxstyle="square,pad=0", facecolor=WHITE,
                            edgecolor="none", zorder=1.5))
ax.text(SX, y(660), "Shared weights", rotation=90, fontsize=12.5 * TYPE_SCALE,
        color=ACCENT, family=FAMILY, fontweight=600, ha="center", va="center",
        zorder=2)

fig.savefig(OUT, dpi=100, facecolor=WHITE)
print(f"wrote {OUT.relative_to(ROOT)}")
