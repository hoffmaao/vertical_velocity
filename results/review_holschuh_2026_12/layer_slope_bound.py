r"""One figure for Nick Holschuh's point 1b (email of 2026-12-17): the apparent vertical motion that sloping
layers add to an ApRES record is smaller than the depth structure we measure.

    cd scripts && python ../results/review_holschuh_2026_12/layer_slope_bound.py [--site SITE]

The simplified version of radar_layer_slopes.{png,pdf} and layer_advection_radar.{png,pdf}; the geometry and
the numbers are those of layer_advection.py (read its docstring), whose functions this script imports.  A
radar riding the surface reads, past a layer sloping by alpha along flow,

    w_app(d) = w(d) + (u_s - u(d)) sin(alpha(d))

so the apparent deflection is the product of the layer slope (measured: radar_layer_slopes_20191226_01.csv, the CReSIS
depth sounder flown along the line) and the horizontal speed of the layer relative to the surface (modelled:
the hybrid MAP's shear, linear in depth, an upper bound in the upper column).

Figure, for a caption: (a) slope of the radar layers relative to the surface in the depth window of the ApRES
fits, positive where a layer rises downstream; the triangles above the panel are the 75 stations and the black
bar over them marks the 15 stations of the first 11 km, where the flight was 0.3-1.5 km to the side.  (b) At the
station under the flight with the steepest layers (or --site; named in the panel), the part of the vertical
velocity profile that is not a straight line in depth (the profile minus the degree 0-1 terms of its fit):
measured (points) with its degree 2-4 fit, against the same part of the apparent deflection from layer
geometry.  (c) Along the line, the amplitude of that part (degrees 2-4): measured A_s with its 1 sigma error
against the apparent deflection; open triangles mark the stations where the flight was more than 200 m from the
line and the two stations off the line (LTG and Lake1).

Needs layer_advection_radar_stations.csv, layer_advection_radar.json, radar_layer_slopes_20191226_01.csv and
radar_bed_20191226_01.csv next to this script, results/paper/velocity_profiles_apres.npz (through
layer_advection.u_rel_profiles), and the pipeline's profiles.nc and legendre_fits.csv (in layer_advection.PIPE).
Writes layer_slope_bound.{png,pdf,json}.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "figures"), str(HERE)]
import matplotlib                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                         # noqa: E402
from matplotlib.colors import Normalize                 # noqa: E402
from matplotlib.legend_handler import HandlerTuple     # noqa: E402
from matplotlib.lines import Line2D                     # noqa: E402

import figstyle as fs                                   # noqa: E402
import style                                            # noqa: E402
from apres.legendre import design_matrix, fit_profile   # noqa: E402
import layer_advection as la                            # noqa: E402

NEAR_M = 200.0                                          # the flight is over the line where the track is this close
SLOPE_LIM_DEG = 1.25                                    # as radar_layer_slopes.py


def station_profiles(site, window, slopes):
    """Depth, measured w, its sigma, and the apparent deflection from layer geometry b at one station (pipeline sign)."""
    ds = xr.open_dataset(la.PIPE / "profiles.nc")
    lf = pd.read_csv(la.PIPE / "legendre_fits.csv").set_index("site")
    sites = [str(s) for s in ds["site"].values]
    i = sites.index(site)
    H = float(lf.loc[site, "thickness_m"])
    depth, w, sw = ds["depth"].values[i], ds["w"].values[i], ds["sigma_w"].values[i]
    good = np.isfinite(depth) & np.isfinite(w) & np.isfinite(sw)
    d, w, sw = depth[good], w[good], sw[good]
    zeta, ur = la.u_rel_profiles([site])[site]
    u_rel = np.interp(1.0 - d / H, zeta, ur)
    alpha = la.slope_profile(float(ds["distance_km"].values[i]), d, H, slopes, window)["radar"]
    b = la.bias(d, u_rel, alpha, w, down=True)
    b = b - b[np.argmin(d)]
    keep = (d / H >= window[0]) & (d / H <= window[1])
    return d[keep], H, w[keep], sw[keep], b[keep], alpha[keep], u_rel[keep]


def beyond_line(d, H, v, sw, window):
    """v minus the degree 0-1 terms of its weighted degree-4 fit, and the degree 2-4 part of that fit."""
    f = fit_profile(d, v, sigma_w=sw, thickness_m=H, degree=4, window=window)
    g = design_matrix(d / H, 4, window)
    return v - g[:, :2] @ f.coefficients[:2], g[:, 2:] @ f.coefficients[2:]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--site", help="station of panel (b); default: steepest layers under the flight")
    args = ap.parse_args()

    tab = pd.read_csv(HERE / "layer_advection_radar_stations.csv").sort_values("distance_km")
    track = pd.read_csv(HERE / "radar_bed_20191226_01.csv")
    tab["track_offset_m"] = np.interp(tab.distance_km, track.distance_km, track.track_offset_m)
    # track_offset_m is measured from the line, and LTG and Lake1 are off the line
    tab["under"] = (tab.track_offset_m <= NEAR_M) & tab.site.str.match(r"G\d-")
    tab["ratio"] = tab.bias_A_s_radar / tab.A_s
    window = tuple(json.loads((HERE / "layer_advection_radar.json").read_text())["window"])

    sl = pd.read_csv(HERE / "radar_layer_slopes_20191226_01.csv")
    grid = sl.pivot_table(index="distance_km", columns="zeta", values="slope_deg", dropna=False)
    smooth = sl.pivot_table(index="distance_km", columns="zeta", values="slope_smooth_deg", dropna=False)
    km, lv = grid.index.to_numpy(float), grid.columns.to_numpy(float)
    slopes = (km, lv, smooth.to_numpy(float))
    in_win = (lv >= window[0]) & (lv <= window[1])

    # the station of (b): under the flight, the steepest smoothed layers in the window (rms over depth)
    steep = np.array([np.sqrt(np.nanmean(np.array([np.interp(x, km, smooth.to_numpy(float)[:, j])
                                                   for j in np.flatnonzero(in_win)]) ** 2))
                      for x in tab.distance_km])
    tab["slope_rms_deg"] = steep
    site = args.site or tab.site[tab.under].iloc[int(np.argmax(steep[tab.under.to_numpy()]))]
    row = tab.set_index("site").loc[site]
    d, H, w, sw, b, alpha, u_rel = station_profiles(site, window, slopes)
    w_dev, w_fit = beyond_line(d, H, w, sw, window)
    b_dev, _ = beyond_line(d, H, b, sw, window)

    style.use_paper_style()
    fig = plt.figure(figsize=(style.TWO_COL, 0.62 * style.TWO_COL))
    gs = fig.add_gridspec(2, 3, width_ratios=[0.62, 1.0, 0.018], height_ratios=[0.72, 1.0], hspace=0.42,
                          wspace=0.05, left=0.085, right=0.93, top=0.93, bottom=0.165)
    ax_a = fig.add_subplot(gs[0, :2])
    cax = fig.add_subplot(gs[0, 2])
    sub = gs[1, :2].subgridspec(1, 2, width_ratios=[0.5, 1.0], wspace=0.30)
    ax_b, ax_c = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])

    # (a) the measured layer slopes in the fit window
    cmap, norm = fs.discrete("gradient", Normalize(-SLOPE_LIM_DEG, SLOPE_LIM_DEG))
    dk, dz = np.median(np.diff(km)), np.median(np.diff(lv))
    ax_a.imshow(grid.to_numpy(float)[:, in_win].T, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest",
                extent=(km[0] - dk / 2, km[-1] + dk / 2, lv[in_win][-1] + dz / 2, lv[in_win][0] - dz / 2),
                zorder=0)
    style.colorbar(fig, plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax, "Layer slope (deg)")
    ax_a.set_ylim(lv[in_win][-1] + dz / 2, lv[in_win][0] - dz / 2)
    # above the frame: the stations (triangles) and, over them, the stretch the flight was to the side of
    above = ax_a.get_xaxis_transform()
    ax_a.plot(tab.distance_km, np.full(len(tab), 1.045), ls="none", marker="v", ms=3.0, mew=0, color=style.INK,
              transform=above, clip_on=False, zorder=6)
    off = tab[~tab.under & (tab.distance_km < 20)]
    ax_a.plot([off.distance_km.min(), off.distance_km.max()], [1.115] * 2, color=style.INK, lw=2.0,
              solid_capstyle="butt", transform=above, clip_on=False, zorder=6)
    ax_a.set_yticks([0.1, 0.2, 0.3, 0.4])
    ax_a.set_ylabel("Relative depth")
    ax_a.set_xlabel("Line distance (km)")
    ax_a.set_xlim(km[0] - 3.4, km[-1] + 1.0)             # room at the left for the panel letter

    # (b) one station: what is not a straight line in depth, measured and apparent deflection
    colour = style.CATEGORICAL[2]
    z = d / H
    order = np.argsort(z)
    ax_b.grid(True, which="major", alpha=0.3, zorder=0)
    ax_b.axvline(0.0, color=style.INK_MUTED, lw=0.6, zorder=1)
    ax_b.plot(w_dev[order], z[order], ls="none", marker=".", ms=2.2, color="0.5", zorder=2)
    ax_b.plot(w_fit[order], z[order], color=style.INK, lw=1.2, zorder=3)
    ax_b.plot(b_dev[order], z[order], color=colour, lw=1.2, zorder=4)
    ax_b.set_ylim(min(window[1], z.max() + 0.02), window[0])
    ax_b.set_yticks([0.1, 0.2, 0.3, 0.4])
    lim = 1.08 * max(np.abs(w_fit).max(), np.abs(w_dev).max(), np.abs(b_dev).max())   # every point in view
    ax_b.set_xlim(-lim, lim)
    ax_b.set_xlabel(r"Nonlinear velocity (m yr$^{-1}$)")
    ax_b.set_ylabel("Relative depth")
    ax_b.text(0.95, 0.45, f"{site}\n{row.distance_km:.1f} km", transform=ax_b.transAxes, ha="right", va="center",
              fontsize=style.FS_TICK)                # clear of the profile, which bends to the left there

    # (c) every station: amplitude of that part, measured against apparent deflection
    ax_c.grid(True, which="major", alpha=0.3, zorder=0)
    lower = np.minimum(tab.A_s_err, 0.9 * tab.A_s)          # a log axis cannot show an error bar below zero
    ax_c.errorbar(tab.distance_km, tab.A_s, yerr=[lower, tab.A_s_err], fmt="none", ecolor="0.55", elinewidth=0.5,
                  capsize=0, zorder=2)
    ax_c.plot(tab.distance_km, tab.A_s, ls="none", marker="D", ms=3.2, color=style.INK, zorder=3)
    u, o = tab[tab.under], tab[~tab.under]
    ax_c.plot(u.distance_km, u.bias_A_s_radar, ls="none", marker="^", ms=3.2, color=colour, zorder=4)
    ax_c.plot(o.distance_km, o.bias_A_s_radar, ls="none", marker="^", ms=3.2, mfc="white", mec=colour, mew=0.7,
              zorder=4)
    ax_c.set_yscale("log")
    ax_c.set_ylim(tab.bias_A_s_radar.min() / 2, (tab.A_s + tab.A_s_err).max() * 6)
    ax_c.minorticks_off()
    ax_c.set_xlim(ax_a.get_xlim())
    ax_c.set_xlabel("Line distance (km)")
    ax_c.set_ylabel(r"Nonlinear amplitude (m yr$^{-1}$)")

    style.panel_letter(ax_a, "a", x=0.022, y=0.86)
    style.panel_letter(ax_b, "b", x=0.115, y=0.92)
    style.panel_letter(ax_c, "c", x=0.055, y=0.92)
    open_tri = Line2D([], [], ls="none", marker="^", ms=3.2, mfc="white", mec=colour, mew=0.7)
    handles = [
        Line2D([], [], ls="none", marker="v", ms=3.0, mew=0, color=style.INK),
        (Line2D([], [], color=style.INK, lw=2.0), open_tri),
        Line2D([], [], color=style.INK, lw=1.2, marker="D", ms=3.2),
        Line2D([], [], color=colour, lw=1.2, marker="^", ms=3.2),
    ]
    labels = ["ApRES stations", "Offset flight", "Measured signal", "Apparent deflection"]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5 * (0.085 + 0.93), 0.07), ncol=4,
               frameon=False, handlelength=2.6, columnspacing=1.8,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)})
    fig.text(0.5, 0.995, " ")                               # the saved box reaches the marks above panel (a)
    style.save(fig, HERE / "layer_slope_bound.png")

    out = dict(
        window=list(window), near_m=NEAR_M,
        panel_b=dict(site=site, distance_km=float(row.distance_km), track_offset_m=float(row.track_offset_m),
                     layer_slope_rms_deg=float(row.slope_rms_deg),
                     layer_slope_range_deg=[float(alpha.min()), float(alpha.max())],
                     u_surface_minus_u_window_bottom_m_yr=float(u_rel[np.argmax(d)]),
                     measured_A_s=float(row.A_s), measured_A_s_err=float(row.A_s_err),
                     deflection_A_s=float(row.bias_A_s_radar), deflection_over_measured=float(row.ratio),
                     deflection_max_abs_beyond_line_m_yr=float(np.abs(b_dev).max()),
                     measured_fit_max_abs_beyond_line_m_yr=float(np.abs(w_fit).max()),
                     sigma_w_median_m_yr=float(np.median(sw))),
        all=dict(n=int(len(tab)), measured_median=float(tab.A_s.median()),
                 deflection_median=float(tab.bias_A_s_radar.median()), ratio_median=float(tab.ratio.median()),
                 n_deflection_below_measured=int((tab.ratio < 1).sum()),
                 n_deflection_below_half=int((tab.ratio < 0.5).sum())),
        under_flight=dict(n=int(len(u)), measured_median=float(u.A_s.median()),
                          deflection_median=float(u.bias_A_s_radar.median()), ratio_median=float(u.ratio.median()),
                          n_deflection_below_measured=int((u.ratio < 1).sum()),
                          n_deflection_below_half=int((u.ratio < 0.5).sum()),
                          n_deflection_below_measured_error=int((u.bias_A_s_radar < u.A_s_err).sum())),
    )
    (HERE / "layer_slope_bound.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
