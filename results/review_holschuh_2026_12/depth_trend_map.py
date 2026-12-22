"""Where the vertical strain rate becomes more negative with depth (more thinning at depth) and where it becomes
more positive (more thickening at depth), along the ApRES line.

D (depth_structure.py) is the mean strain rate over the lower half of the fit window (0.27-0.48 H) minus the mean
over its upper half (0.06-0.27 H), 1e-3/yr; D < 0 = more thinning (or less thickening) at depth, D > 0 = more
thickening (or less thinning) at depth.  Significant = |D| > 1.96 sigma.  Stations whose samples cover < 0.9 of the window (9, among them G2-20-05,
whose lower half rests on one sample) are drawn grey and left out of the counts and segments.

(a) map: BedMachine bed, surface flow direction, stations coloured by D (open = not significant);
(b) along the line: radar bed (leading edge of the basal echo) and BedMachine bed under the stations;
(c) along the line: strain rate in the upper and lower halves of the window at each station, the segment between
    them coloured by the sign of D.

Run from the project root:  python results/review_holschuh_2026_12/depth_trend_map.py
Writes depth_trend_map.{png,pdf} and depth_trend_segments.csv beside this script.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts" / "figures")]
import matplotlib                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                         # noqa: E402
from matplotlib.colors import TwoSlopeNorm              # noqa: E402
from matplotlib.lines import Line2D                     # noqa: E402

import style                                            # noqa: E402

BEDMACHINE = Path.home() / ".cache/icepack/NSIDC-0756_BedMachineAntarctica_19700101-20191001_V04.1.nc"
VELOCITY = Path("/media/andrew/wd1/projects/ismip7/antarctica/data/velocity/antarctica_ice_velocity_450m_v2.nc")
FIG3B = "G2-38-05"
DLIM = 1.5
MIN_COVER = 0.9


def main():
    s = pd.read_csv(HERE / "depth_structure_stations.csv")
    s = s[s.online].sort_values("dist").reset_index(drop=True)
    s["good"] = s.cover >= MIN_COVER
    s["sig"] = (np.abs(s.D) > 1.96 * s.sD) & s.good
    rb = pd.read_csv(HERE / "radar_bed_20191226_01.csv")

    pad = 12e3
    x0, x1, y0, y1 = s.x.min() - pad, s.x.max() + pad, s.y.min() - pad, s.y.max() + pad
    bm = xr.open_dataset(BEDMACHINE)
    bed = bm.bed.sel(x=slice(x0, x1), y=slice(y1, y0)).astype(float)
    px, py = xr.DataArray(s.x.values, dims="p"), xr.DataArray(s.y.values, dims="p")
    s["bed_bm"] = bed.interp(x=px, y=py).values
    vel = xr.open_dataset(VELOCITY)
    sub = dict(x=slice(x0, x1), y=slice(y1, y0))
    vx, vy = vel.VX.sel(**sub)[::8, ::8], vel.VY.sel(**sub)[::8, ::8]

    style.use_paper_style()
    fig = plt.figure(figsize=(style.TWO_COL, 1.05 * style.TWO_COL))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 0.75, 1.15], hspace=0.28)
    axm = fig.add_subplot(gs[0])
    axb = fig.add_subplot(gs[1])
    axe = fig.add_subplot(gs[2], sharex=axb)

    cmap = plt.get_cmap(style.DIV_VELOCITY)
    norm = TwoSlopeNorm(0.0, -DLIM, DLIM)

    # (a) map
    km = 1e-3
    im = axm.pcolormesh(bed.x * km, bed.y * km, bed, cmap="Greys_r", shading="auto", rasterized=True)
    axm.quiver(vx.x * km, vx.y * km, vx, vy, color="0.35", width=0.004, scale=12000, headwidth=3)
    axm.plot(s.x * km, s.y * km, color="0.6", lw=0.6, zorder=2)
    bad = ~s.good
    axm.scatter(s.x[bad] * km, s.y[bad] * km, s=22, marker="x", color="0.55", lw=0.8, zorder=3)
    for sig, kw in [(False, dict(facecolors="white", edgecolors=cmap(norm(s.D[~s.sig & s.good])), linewidths=1.0)),
                    (True, dict(c=s.D[s.sig], cmap=cmap, norm=norm, edgecolors="k", linewidths=0.3))]:
        m = (s.sig == sig) & s.good
        axm.scatter(s.x[m] * km, s.y[m] * km, s=22, zorder=3, **kw)
    f3 = s[s.site == FIG3B].iloc[0]
    axm.annotate("Fig. 3b", (f3.x * km, f3.y * km), (8, -10), textcoords="offset points", fontsize=7)
    for d in (0, 20, 40, 60):
        r = s.iloc[np.argmin(np.abs(s.dist - d))]
        axm.annotate(f"{d:g} km", (r.x * km, r.y * km), (-28, 4), textcoords="offset points", fontsize=7)
    axm.set_aspect("equal")
    axm.set_xlabel("x (km)")
    axm.set_ylabel("y (km)")
    axm.set_xlim(float(bed.x.min()) * km, float(bed.x.max()) * km)
    axm.set_ylim(s.y.min() * km - 6, s.y.max() * km + 6)
    cb = fig.colorbar(im, cax=axm.inset_axes([1.015, 0.0, 0.018, 1.0]))
    cb.set_label("Bed elevation (m)")
    axm.set_title("a", loc="left", fontweight="bold")
    axm.set_title("Stations coloured as the bars in c; open = not significant; arrows = flow", loc="right", fontsize=7)

    # (b) bed along the line
    rbed = rb.radar_surface_m - rb.leading_edge_depth_m
    axb.plot(rb.distance_km, rbed, color="k", lw=0.8, label="Radar bed")
    axb.plot(s.dist, s.bed_bm, "--", color="0.4", lw=0.8, label="BedMachine bed")
    axb.set_ylabel("Bed elevation (m)")
    axb.legend(loc="lower left", frameon=False, fontsize=7)
    axb.tick_params(labelbottom=False)
    axb.set_title("b", loc="left", fontweight="bold")

    # (c) upper vs lower half strain rate
    for _, r in s.iterrows():
        if not r.good:
            continue
        c = cmap(norm(r.D))
        axe.plot([r.dist, r.dist], [r.e_up, r.e_lo], color=c, lw=2.2 if r.sig else 1.0,
                 alpha=1.0 if r.sig else 0.6, solid_capstyle="butt")
    g = s[s.good]
    axe.plot(g.dist, g.e_up, "o", ms=2.6, mfc="white", mec="k", mew=0.5, ls="none")
    axe.plot(g.dist, g.e_lo, "o", ms=2.6, mfc="k", mec="k", ls="none")
    axe.plot(s.dist[~s.good], s.e_up[~s.good], "x", ms=3.5, color="0.55", ls="none")
    axe.axhline(0, color="0.6", lw=0.5)
    axe.axvline(f3.dist, color="0.7", lw=0.5, ls=":")
    axe.set_xlabel("Distance along line (km)")
    axe.set_ylabel(f"Vertical strain rate ({style.STRAIN_UNIT})")
    hand = [Line2D([], [], marker="o", ls="none", mfc="white", mec="k", ms=4, label="Upper half"),
            Line2D([], [], marker="o", ls="none", mfc="k", mec="k", ms=4, label="Lower half"),
            Line2D([], [], color=cmap(norm(-DLIM)), lw=2.2, label="More thinning at depth"),
            Line2D([], [], color=cmap(norm(DLIM)), lw=2.2, label="More thickening at depth"),
            Line2D([], [], marker="x", ls="none", color="0.55", ms=4, label="Window poorly sampled")]
    axe.legend(handles=hand, loc="lower right", frameon=False, fontsize=7, ncol=2)
    axe.set_title("c", loc="left", fontweight="bold")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb2 = fig.colorbar(sm, cax=axe.inset_axes([1.015, 0.0, 0.018, 1.0]))
    cb2.set_label(f"Lower minus upper ({style.STRAIN_UNIT})")

    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"depth_trend_map.{ext}", dpi=300, bbox_inches="tight")

    # contiguous runs of significant stations with the same sign
    s = s[s.good].reset_index(drop=True)
    sign = np.where(s.sig, np.sign(s.D), 0).astype(int)
    rows, i = [], 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sign[j + 1] == sign[i]:
            j += 1
        rows.append(dict(start_km=s.dist[i], end_km=s.dist[j], n=j - i + 1,
                         kind={-1: "more thinning at depth", 1: "more thickening at depth", 0: "not significant"}[sign[i]],
                         median_D=np.median(s.D[i:j + 1]), median_eps=np.median(s.eps[i:j + 1])))
        i = j + 1
    seg = pd.DataFrame(rows)
    seg.to_csv(HERE / "depth_trend_segments.csv", index=False, float_format="%.2f")
    print(seg.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    for nm, m in [("thinning column", s.eps < 0), ("thickening column", s.eps > 0)]:
        t = s[m]
        print(f"{nm}: {len(t)}; sig more thinning at depth {int(((t.D < 0) & t.sig).sum())}, "
              f"sig more thickening at depth {int(((t.D > 0) & t.sig).sum())}")


if __name__ == "__main__":
    main()
