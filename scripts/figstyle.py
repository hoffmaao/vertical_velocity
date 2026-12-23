r"""House figure style for the Thwaites vertical-velocity paper.

The group's figures emulate Morrow, Ghelichkhan & Kramer (2026), whose
figure code is github.com/sghelichkhani/morrow2026 (@ 832e49f). This module
restates that grammar so every figure here follows it; change a value here,
not in a figure. Sources, by file in that repository:

``parallel_scaling/plot_paper_figures.py``, ``reported.py``
    Times serif text with STIX math; series in a fixed colour + marker (red
    #d62728 circles, blue #3182bd squares, black diamonds, green #2ca02c
    triangles, purple #9467bd), a marker on every data point, line width
    1.9 / marker size 8.5 at their drawing size; ``grid(which="both",
    alpha=0.3)``; panel letters in light-grey circles at the top left of each
    axes; one framed legend across the top of the figure, shared by every panel.
``verification/tracy/plot_solution.py``, ``verification/vauclin/plot_solution.py``
    field panels attached with no gaps and no ticks; 10 discrete colour bands
    in panels and colour bars alike; a rotated row label on the left; one colour
    bar per row on the right.
``parallel_scaling/figstyle.py``
    ``save``: figures written without creation timestamps, so regenerating an
    unchanged figure gives an empty git diff.

Morrow et al. draw at 9-12 inches with 15-17 pt text and scale the figures
down on the page. Here they are drawn at print size (Copernicus full width
17.8 cm), with every length scaled by the same ~0.58, so the PDF needs no
rescaling. Map panels, which Morrow et al. leave bare, carry a scale bar
(polar stereographic, so no north arrow). Panel letters are lower case, as
in their mass-conservation figure and the Copernicus caption convention.
Departures from Morrow et al., by the authors' choice: panels carry no headings
(their yellow title boxes), row labels are plain text, and figure text has no
white outline; the caption says what each panel shows.

    import figstyle as fs
    fs.apply_rc()
    fig, axs, caxs = fs.map_grid(2, [2, 1], aspect)
    m = fs.tri_field(axs[0][0], tri, v, "theta", norm)
    fs.colorbar(fig, m, caxs[0][0], label)
    fs.panel_letter(axs[0][0], "a"); fs.row_label(axs[0][0], r"$\theta_A$")
    fs.save(fig, path)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Circle, PathPatch
from matplotlib.textpath import TextPath
from matplotlib.ticker import LogFormatterMathtext, MaxNLocator
from matplotlib.transforms import Affine2D, ScaledTranslation

# ── series grammar (reported.py) ───────────────────────────────────────────
RED, BLUE, BLACK, GREEN, PURPLE = "#d62728", "#3182bd", "#000000", "#2ca02c", "#9467bd"
GREY = "gray"
LW, MS = 1.1, 4.5                 # their 1.9 / 8.5, scaled to print size

# ── panel letters (plot_paper_figures.py) ──────────────────────────────────
LETTER_FILL, LETTER_EDGE, LETTER_LW = "lightgrey", "black", 0.6
LETTER_R = 6.1      # points: radius of the circle, the size the earlier text-box circle had
LETTER_GAP = 3.5    # points between a corner letter's circle and each axis beside it

# ── page and type ──────────────────────────────────────────────────────────
FULL = 17.8 / 2.54                 # inches
DPI = 300
FS, FS_LABEL, FS_TICK = 8.5, 9.0, 7.5
N_LEVELS = 10                      # discrete colour bands

# ── field styles: colormap, symmetric about zero ───────────────────────────
STYLES = {
    "theta":      ("RdBu_r", True),
    "difference": ("RdBu_r", True),
    "residual":   ("RdBu_r", True),
    "gradient":   ("RdBu_r", True),
    "speed":      ("magma",  False),
    "ratio":      ("Blues_r", False),
    "elevation":  ("cividis", False),
    "strain":     ("RdBu_r", True),
    "relief":     ("Greys_r", False),    # background under coloured symbols
    "power":      ("bone",    False),    # radar return
    "share":      ("viridis", False),
    "reduction":  ("Blues",   False),    # fraction of an uncertainty removed, white where none
}
MINUS = "\N{MINUS SIGN}"
HALO_LIGHT = [pe.Stroke(linewidth=1.9, foreground="white"), pe.Normal()]
HALO_DARK = [pe.Stroke(linewidth=1.9, foreground=BLACK), pe.Normal()]


def apply_rc():
    """Morrow et al. rcParams (Times, STIX math), at print size; call once before plotting."""
    plt.rcParams.update({
        "font.family": "serif",
        # STIX General (Times-based, TrueType, bundled with matplotlib) stands in where
        # Times New Roman is not installed; the OpenType Nimbus Roman embeds as a CFF
        # font that PDF readers flag as mismatched.
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS_LABEL,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "lines.linewidth": LW, "lines.markersize": MS, "axes.unicode_minus": True,
        "legend.edgecolor": "black", "legend.fancybox": False, "legend.framealpha": 1.0,
        "patch.linewidth": 0.6,
        "figure.dpi": 100, "savefig.dpi": DPI, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def grid(ax):
    """plot_paper_figures.py: major and minor grid, alpha 0.3, under the data."""
    ax.grid(True, which="both", alpha=0.3, zorder=0)
    ax.set_axisbelow(True)


def panel_letter(ax, letter, x=0.075, y=0.91, facecolor=None, corner=None):
    """Grey-circle panel letter (plot_paper_figures.panel_letter), the glyph centred in the circle.

    The circle is centred at (x, y) in axes fractions, at the top left by default.  With
    ``corner`` ("lower left", "upper left", "lower right" or "upper right") it sits in that corner
    instead, LETTER_GAP points clear of both axes, so as far from the one as from the other.
    ``facecolor`` replaces the grey fill, for letters that also key a mark elsewhere.

    The circle has one size for every letter, and the glyph is drawn as its outline with the
    middle of its ink on the circle's centre: centring the text box instead would set letters with
    an ascender (b, d) high in the circle and letters with a descender (g) low."""
    dx = dy = 0.0                                   # points from (x, y) to the circle's centre
    if corner is not None:
        vertical, horizontal = corner.split()
        x, y = float(horizontal == "right"), float(vertical == "upper")
        dx = (LETTER_R + LETTER_GAP) * (-1 if horizontal == "right" else 1)
        dy = (LETTER_R + LETTER_GAP) * (-1 if vertical == "upper" else 1)
    # points, measured from the point (x, y) of the axes
    at = Affine2D().scale(1 / 72) + ax.figure.dpi_scale_trans + ScaledTranslation(x, y, ax.transAxes)
    ax.add_artist(Circle((dx, dy), LETTER_R, transform=at, facecolor=facecolor or LETTER_FILL,
                         edgecolor=LETTER_EDGE, lw=LETTER_LW, clip_on=False, zorder=6,
                         gid="panel_letter"))
    glyph = TextPath((0, 0), letter, size=FS)
    ink = glyph.get_extents()
    centre = Affine2D().translate(dx - (ink.x0 + ink.x1) / 2, dy - (ink.y0 + ink.y1) / 2)
    ax.add_artist(PathPatch(glyph, transform=centre + at, facecolor="black", lw=0, clip_on=False,
                            zorder=6, gid="panel_letter"))


def row_label(ax, text, x=-0.06):
    """Rotated row label outside the left edge (tracy/plot_solution.py), as plain text."""
    ax.text(x, 0.5, text, transform=ax.transAxes, rotation=90, ha="right", va="center",
            fontsize=FS)


def _middle(fig, axes):
    """Figure-fraction x halfway across ``axes`` as the layout places them; 0.5 without axes.

    A legend anchored by its bbox, as these are, takes no part in the layout, so running the
    layout here leaves the axes where the saved figure has them."""
    axes = [] if axes is None else list(axes)
    if not axes:
        return 0.5
    if fig.get_layout_engine() is not None:
        fig.get_layout_engine().execute(fig)
    boxes = [a.get_position() for a in axes]
    return (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2


def top_legend(fig, handles, ncol=None, y=1.0, frameon=True, center_on=None):
    """One legend across the top of the figure, shared by every panel; its lower edge sits at
    figure fraction ``y``.  Framed, unless ``frameon`` is False.  Centred on the figure, or on
    the axes in ``center_on``, so that labels beside them do not pull it off their middle."""
    return fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(_middle(fig, center_on), y),
                      ncol=ncol or len(handles), frameon=frameon, handlelength=1.8,
                      columnspacing=1.4, borderpad=0.4)


def bottom_legend(fig, handles, ncol=None, y=0.0, frameon=True, center_on=None):
    """top_legend's counterpart across the bottom of the figure: its upper edge sits at figure
    fraction ``y``."""
    return fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(_middle(fig, center_on), y),
                      ncol=ncol or len(handles), frameon=frameon, handlelength=1.8,
                      columnspacing=1.4, borderpad=0.4)


def num(x, spec):
    """Format a number for figure text with a true minus sign, as on the tick labels."""
    return format(x, spec).replace("-", MINUS)


def sci(x, digits=0):
    r"""Mathtext scientific notation, e.g. 5e6 -> $5 \times 10^{6}$."""
    e = int(np.floor(np.log10(abs(x))))
    return rf"${x / 10 ** e:.{digits}f} \times 10^{{{e}}}$"


# ── colour limits ──────────────────────────────────────────────────────────
def nice(x):
    """Round up to 1, 2, 2.5 or 5 times a power of ten, so colour-bar ends are round."""
    if x <= 0:
        return 1.0
    p = 10 ** np.floor(np.log10(x))
    return float(min(m * p for m in (1, 2, 2.5, 5, 10) if m * p >= x * (1 - 1e-9)))


def limits(a, kind, percentile=1.0):
    """Robust colour limits: percentile-clipped, symmetric where the sign matters, rounded."""
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if STYLES[kind][1]:
        m = nice(np.percentile(np.abs(a), 100 - percentile))
        return -m, m
    return 0.0, nice(np.percentile(a, 100 - percentile))


# ── attached map panels (tracy/plot_solution.py layout) ────────────────────
def map_grid(nrows, groups, aspect, width=FULL, left=0.30, right=0.55, top=0.12, bottom=0.06,
             cbar_w=0.10, cbar_pad=0.05, group_gap=0.62, hgap=0.04):
    r"""Rows of attached map panels, ``groups`` panels per colour bar (e.g. [2, 1]: two
    panels sharing one colour bar, then a third with its own), sized so each panel shows
    the map at ``aspect`` = height / width with no distortion. Lengths are in inches.

    Returns the figure, ``axs[r][c]`` and ``caxs[r][g]`` (one colour-bar axes per group)."""
    n = sum(groups)
    fixed = left + right + len(groups) * (cbar_pad + cbar_w) + (len(groups) - 1) * group_gap
    w = (width - fixed) / n
    h = w * aspect
    height = top + nrows * h + (nrows - 1) * hgap + bottom
    fig = plt.figure(figsize=(width, height))
    axs, caxs = [], []
    for r in range(nrows):
        y0 = height - top - (r + 1) * h - r * hgap
        x, row, crow = left, [], []
        for g in groups:
            for _ in range(g):
                ax = fig.add_axes([x / width, y0 / height, w / width, h / height])
                ax.set_xticks([])
                ax.set_yticks([])
                row.append(ax)
                x += w
            x += cbar_pad
            crow.append(fig.add_axes([x / width, (y0 + 0.06 * h) / height, cbar_w / width,
                                      0.88 * h / height]))
            x += cbar_w + group_gap
        axs.append(row)
        caxs.append(crow)
    return fig, axs, caxs


def frame(ax, box, scale=False):
    """Fix a map panel to ``box`` = (x0, x1, y0, y1) in metres, bare as in Morrow et al."""
    ax.set(xlim=box[:2], ylim=box[2:])
    ax.set_xticks([])
    ax.set_yticks([])
    if scale:
        scalebar(ax)


def scalebar(ax, loc=(0.07, 0.06), color=BLACK, km=None):
    """Kilometre scale bar sized to a round fifth of the panel width, or ``km`` long where a
    small panel leaves too little blank space for that."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    raw = abs(x1 - x0) / 5e3
    mag = 10 ** np.floor(np.log10(raw))
    L = float(km) if km else float(min([1, 2, 5, 10], key=lambda m: abs(m * mag - raw)) * mag)
    bx, by = x0 + loc[0] * (x1 - x0), y0 + loc[1] * (y1 - y0)
    ax.plot([bx, bx + L * 1e3], [by, by], color=color, lw=2.0, solid_capstyle="butt",
            zorder=6, path_effects=HALO_LIGHT)
    ax.annotate(f"{L:g} km", (bx + L * 5e2, by), textcoords="offset points", xytext=(0, 3),
                ha="center", fontsize=FS_TICK, color=color, zorder=6)


def tri_field(ax, tri, v, kind, norm=None):
    r"""Field in ``N_LEVELS`` discrete bands on ``tri``, rasterized under vector overlays.
    ``norm`` defaults to :func:`limits`; a LogNorm gives log-spaced bands."""
    cmap = STYLES[kind][0]
    if norm is None:
        norm = Normalize(*limits(v, kind))
    log = isinstance(norm, LogNorm)
    lv = bands(norm)
    if log:
        v = np.maximum(v, 0.5 * norm.vmin)
    lo, hi = np.nanmin(v) < lv[0], np.nanmax(v) > lv[-1]
    extend = {(1, 1): "both", (1, 0): "min", (0, 1): "max"}.get((int(lo), int(hi)), "neither")
    m = ax.tricontourf(tri, v, lv, cmap=cmap, norm=norm if log else None, extend=extend, zorder=0)
    ax.set_rasterization_zorder(0.5)
    return m


def bands(norm):
    """The ``N_LEVELS`` + 1 band edges of ``norm`` (log-spaced for a LogNorm)."""
    if isinstance(norm, LogNorm):
        return np.geomspace(norm.vmin, norm.vmax, N_LEVELS + 1)
    return np.linspace(norm.vmin, norm.vmax, N_LEVELS + 1)


def grid_field(ax, x, y, v, kind, norm):
    r"""Gridded field (rows along ``y``) in ``N_LEVELS`` discrete bands, rasterized under
    vector overlays, as :func:`tri_field` for a regular grid."""
    lv = bands(norm)
    log = isinstance(norm, LogNorm)
    if log:
        v = np.where(np.isfinite(v), np.maximum(v, 0.5 * norm.vmin), np.nan)
    lo, hi = np.nanmin(v) < lv[0], np.nanmax(v) > lv[-1]
    extend = {(1, 1): "both", (1, 0): "min", (0, 1): "max"}.get((int(lo), int(hi)), "neither")
    m = ax.contourf(x, y, v, lv, cmap=STYLES[kind][0], norm=norm if log else None,
                    extend=extend, zorder=0)
    ax.set_rasterization_zorder(0.5)
    return m


def discrete(kind, norm):
    r"""(cmap, BoundaryNorm) in ``N_LEVELS`` bands, for symbols and image cells coloured
    like a banded field."""
    from matplotlib.colors import BoundaryNorm
    cmap = plt.get_cmap(STYLES[kind][0])
    return cmap, BoundaryNorm(bands(norm), cmap.N, extend="both")


def colorbar(fig, mappable, cax, label):
    """Discrete-band colour bar with its label rotated alongside (tracy/plot_solution.py)."""
    cb = fig.colorbar(mappable, cax=cax)
    cb.set_label(label, rotation=90, labelpad=4)
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(width=0.5, length=2.5, labelsize=FS_TICK)
    lv = np.asarray(mappable.levels if hasattr(mappable, "levels") else mappable.norm.boundaries)
    if np.all(lv > 0) and lv[-1] / lv[0] > 50:
        cb.set_ticks([10.0 ** k for k in range(int(np.ceil(np.log10(lv[0]))),
                                               int(np.floor(np.log10(lv[-1]))) + 1)])
        cb.ax.yaxis.set_major_formatter(LogFormatterMathtext())
    else:
        t = MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]).tick_values(lv[0], lv[-1])
        eps = 1e-9 * (lv[-1] - lv[0])
        cb.set_ticks(t[(t >= lv[0] - eps) & (t <= lv[-1] + eps)])
        cb.ax.yaxis.set_major_formatter(lambda v, _: num(float(f"{v:.3g}"), "g"))
    return cb


def grounding_line(ax, tri, haf, color=BLACK, lw=0.8, ls="-"):
    """Grounding line = zero contour of height above flotation, haloed so it reads on any fill:
    a black line gets a white halo, a coloured one a black halo."""
    cs = ax.tricontour(tri, haf, levels=[0.0], colors=color, linewidths=lw, linestyles=ls)
    cs.set(path_effects=HALO_LIGHT if color == BLACK else HALO_DARK)
    return cs


def verification(ax, items):
    """A checklist panel: a check, a claim, and the evidence under it in grey."""
    ax.axis("off")
    yy, step = 0.80, 0.80 / max(len(items), 1)
    for head, sub in items:
        kw = dict(transform=ax.transAxes, va="center", in_layout=False)
        ax.text(0.02, yy, "\N{CHECK MARK}", color=GREEN, fontsize=FS + 1, fontfamily="DejaVu Sans",
                **kw)   # Times has no check mark
        ax.text(0.10, yy, head, fontsize=FS, color=BLACK, **kw)
        ax.text(0.10, yy - 0.42 * step, sub, fontsize=FS_TICK, color="0.35", **kw)
        yy -= step


# ── output (parallel_scaling/figstyle.py) ──────────────────────────────────
_PDF_METADATA = {"CreationDate": None, "Producer": None, "Creator": None}
_PNG_METADATA = {"Software": ""}


def save(fig, path, pad_inches=0.04):
    """PNG at 300 dpi and a vector PDF (fills rasterized), with no embedded timestamp."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext, meta in (("png", _PNG_METADATA), ("pdf", _PDF_METADATA)):
        fig.savefig(str(path.with_suffix(f".{ext}")), bbox_inches="tight",
                    pad_inches=pad_inches, metadata=dict(meta))
    plt.close(fig)
    print(f"Saved {path.with_suffix('')}.{{png,pdf}}", flush=True)
