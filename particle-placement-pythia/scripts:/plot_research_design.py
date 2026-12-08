"""plot_research_design.py: Draws Figure 1, the two-stage research design (schematic).

Requires: matplotlib
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Ellipse, Polygon, Rectangle

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "visuals"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, LIGHT_BLUE = "#2A6BB8", "#A6C1E3"
ORANGE, LIGHT_ORANGE = "#C2702E", "#E7C2A3"
INK, GRAY = "#222222", "#333333"
_names = {f.name for f in font_manager.fontManager.ttflist}
FONT = "Times New Roman" if "Times New Roman" in _names else "Liberation Serif"
FS = 12

W, H = 453, 290
ROWS = [66, 148, 230]
LX, TX, CX0 = 46, 196, 306
BAR_W, BAR_GAP, BAR_H = 22, 14, 34
SCHEMA = (0.62, 0.38)

plt.rcParams.update({"font.family": FONT, "font.size": FS, "pdf.fonttype": 42, "svg.fonttype": "none"})
fig = plt.figure(figsize=(W / 72, H / 72))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


def text(x, y, s, italic=False, rot=0, bold=False):
    ax.text(x, y, s, ha="center", va="center", rotation=rot, color=INK, fontsize=FS,
            fontstyle="italic" if italic else "normal", fontweight="bold" if bold else "normal", zorder=6)


def line(pts, color=INK, lw=0.9):
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=lw, zorder=4,
            solid_capstyle="butt", solid_joinstyle="miter")


def doc_icon(cx, cy):
    x, y, w, h, f = cx - 9, cy - 12, 18, 24, 6
    ax.add_patch(Polygon([(x, y), (x + w - f, y), (x + w, y + f), (x + w, y + h), (x, y + h)],
                         closed=True, fc=LIGHT_BLUE, ec=BLUE, lw=0.9, zorder=3))
    line([(x + w - f, y), (x + w - f, y + f), (x + w, y + f)], color=BLUE, lw=0.8)
    for k in range(3):
        line([(x + 3.5, y + 10 + 4.5 * k), (x + w - 3.5, y + 10 + 4.5 * k)], color=BLUE, lw=0.7)


def net_icon(cx, cy):
    layers, xs = [[-6, 6], [-9, 0, 9], [-6, 6]], [cx - 12, cx, cx + 12]
    for i in range(2):
        for a in layers[i]:
            for b in layers[i + 1]:
                line([(xs[i], cy + a), (xs[i + 1], cy + b)], color=ORANGE, lw=0.5)
    for i, ys in enumerate(layers):
        for a in ys:
            ax.add_patch(Ellipse((xs[i], cy + a), 5.5, 5.5, fc=LIGHT_ORANGE, ec=ORANGE, lw=0.8, zorder=5))


def cyl_icon(cx, cy):
    w, h, eh = 22, 24, 6
    top, bot = cy - h / 2, cy + h / 2
    ax.add_patch(Ellipse((cx, bot), w, eh, fc="white", ec=ORANGE, lw=0.9, zorder=3))
    ax.add_patch(Rectangle((cx - w / 2, top), w, h, fc="white", ec="none", zorder=3))
    line([(cx - w / 2, top), (cx - w / 2, bot)], color=ORANGE)
    line([(cx + w / 2, top), (cx + w / 2, bot)], color=ORANGE)
    ax.add_patch(Ellipse((cx, top), w, eh, fc="white", ec=ORANGE, lw=0.9, zorder=5))


LABELS = [["Human", "corpus data"], ["Pythia-6.9B"], ["The Pile"]]
ICONS = [doc_icon, net_icon, cyl_icon]
EXAMPLES = [["take that time off"],
            ["They will take off that time.", "They will take that time off."],
            ["take off that time", "take that time off"]]
BAR_STYLE = [(BLUE, BLUE), (ORANGE, ORANGE), (LIGHT_ORANGE, ORANGE)]
MEASURE = ["order used", "probability", "frequency"]

for r, cy in enumerate(ROWS):
    n = len(LABELS[r])
    top, bottom = cy - 25, cy + 9 + 13 * (n - 1) + 6
    off = (cy + 10) - (top + bottom) / 2
    ICONS[r](LX, cy - 13 + off)
    for k, s in enumerate(LABELS[r]):
        text(LX, cy + 9 + 13 * k + off, s)
    for k, s in enumerate(EXAMPLES[r]):
        text(TX, cy + 10 - 7 * (len(EXAMPLES[r]) - 1) + 14 * k, s, italic=True)
    base = cy + 12
    fill, edge = BAR_STYLE[r]
    for j, v in enumerate(SCHEMA):
        bx = CX0 + j * (BAR_W + BAR_GAP)
        ax.add_patch(Rectangle((bx, base - v * BAR_H), BAR_W, v * BAR_H, fc=fill, ec=edge, lw=0.8, zorder=3))
        text(bx + BAR_W / 2, base + 11, ["joined", "split"][j])
    line([(CX0 - 4, base), (CX0 + 2 * BAR_W + BAR_GAP + 4, base)], color=GRAY, lw=0.8)
    text(CX0 + BAR_W + BAR_GAP / 2, base + 25, MEASURE[r])

RULE_R = 388
line([(0, 4), (RULE_R, 4)], lw=0.9)
text(LX, 17, "Data source", bold=True)
text(TX, 17, "Example", bold=True)
text(CX0 + BAR_W + BAR_GAP / 2, 17, "Measure", bold=True)
line([(0, 30), (RULE_R, 30)], lw=0.6)
line([(0, H - 4), (RULE_R, H - 4)], lw=0.9)


def bracket(x, ya, yb, label):
    line([(x - 6, ya), (x, ya), (x, yb), (x - 6, yb)], lw=0.9)
    text(x + 10, (ya + yb) / 2, label, rot=90)


bracket(404, ROWS[0] - 4, ROWS[1] - 4, "Stage 1")
bracket(434, ROWS[0] - 4, ROWS[2] - 4, "Stage 2")

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_research_design.{ext}", dpi=300)
plt.close(fig)
print(f"Saved fig_research_design (png and pdf) in {OUT}")
