r"""Paper Fig. S8 - the apparent vertical motion that sloping englacial layers add to an ApRES record, against the
depth structure measured.

The radar sits on the surface and moves with the surface ice.  An englacial layer is a material surface: at
depth d it moves with the ice there, horizontally at u(d) and vertically at w(d).  Where the ice shears, u(d) <
u_s and the layer slides upstream past the radar, so if it slopes along flow by alpha (positive where it rises
downstream relative to the surface) its depth under the radar changes even without vertical strain:

    w_app(d) = w(d) cos(alpha) + (u_s - u(d)) sin(alpha)                                   (1)

measured along the normal to the layer, the radar's line of sight.  The projection is second order in alpha; the
second term is first order and dominates.  The pipeline references w to the shallowest coherent segment d0, so
the error in the profile it fits is b(d) = [w_app(d) - w(d)] - [w_app(d0) - w(d0)].  That the specular point
sits d tan(alpha) off nadir and samples w there is a smaller effect, below 0.03 m/yr for alpha < 1.5 deg, d <
1000 m and |dw/dx| < 1e-3 /yr, and is left out.

alpha is the slope of the radar layers smoothed over 1 km (radar_layer_slopes.py), interpolated at each station.
u_s - u(d) is the along-flow shear of the hybrid MAP, linear in depth (vertical degree 1) and so larger in the
upper column than Glen's law would make it.  b is projected on the paper's basis (apres.legendre.fit_profile,
same window, weights and degree) and its degree 2-4 amplitude compared with the measured shear amplitude A_s; the
corrected profiles w - b are refitted with the paper's shear test.

Figure: (a) slope of the radar layers relative to the surface, smoothed over 1 km, in the depth window of the
ApRES fits, positive where a layer rises downstream; the triangles above the panel are the 75 stations.  (b) At
the station under the flight with the steepest layers (or --site; named in the panel), the part of the vertical
velocity profile that is not a straight line in depth: measured (points) with its degree 2-4 fit, against the
same part of the apparent deflection.  (c) Along the line, the amplitude of that part (degrees 2-4): measured A_s
with its 1 sigma error against the apparent deflection; open triangles mark the stations where the flight was
more than 200 m from the line and the two stations off the line (LTG and Lake1).

Usage
-----
    python scripts/figures/apparent_deflection.py [--site SITE]

Needs results/layer_slopes/ (radar_layer_slopes.py), results/paper/velocity_profiles_apres.npz (the hybrid MAP's
velocity profiles at the stations) and the pipeline's profiles.nc and legendre_fits.csv.  Writes
figures/strain_pipeline/apparent_deflection.{png,pdf}, results/layer_slopes/apparent_deflection.json and
apparent_deflection_stations.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import matplotlib                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                         # noqa: E402
from matplotlib.colors import Normalize                 # noqa: E402
from matplotlib.lines import Line2D                     # noqa: E402

import figstyle as fs                                   # noqa: E402
import paths                                            # noqa: E402
import style                                            # noqa: E402
from apres.legendre import design_matrix, fit_profile   # noqa: E402
from fit_legendre import choose_window                  # noqa: E402

OUT = paths.RESULTS / "layer_slopes"
SLOPES = OUT / "radar_layer_slopes_20191226_01.csv"
MIN_SEGMENTS = 100                                      # the paper's screen (fit_legendre.py default)
NEAR_M = 200.0                                          # the flight is over the line where the track is this close
SLOPE_LIM_DEG = 1.25                                    # colour limits of (a), ten bands


def deflection(d, u_rel, alpha_deg, w):
    """b(d) of the module docstring for a w positive downward, the pipeline's convention (its dw/d(depth) is the
    strain rate); referenced to the shallowest segment."""
    a = np.radians(alpha_deg)
    b = -u_rel * np.sin(a) + w * (np.cos(a) - 1.0)
    return b - b[np.argmin(d)]


def u_rel_profiles(names):
    """Along-flow u_s - u(zeta) at each station from the hybrid MAP (zeta = 0 bed, 1 surface)."""
    z = np.load(paths.RESULTS / "paper" / "velocity_profiles_apres.npz")
    st = [str(s) for s in z["station"]]
    zeta, u = z["zeta"], z["u"]
    out = {}
    for n in names:
        if n not in st:
            continue
        uu = u[st.index(n)]
        s_hat = uu[-1] / np.linalg.norm(uu[-1])
        u_par = uu @ s_hat
        out[n] = (zeta, u_par[-1] - u_par)          # >= 0 where the ice at depth is slower
    return out


def slope_at(dist_km, zeta, slopes):
    """alpha (deg) at a station: the smoothed slopes at its distance on each level (linear, skipping bins without a
    slope), then linear in zeta between the levels."""
    km, lv, grid = slopes
    prof = np.array([np.interp(dist_km, km[np.isfinite(g)], g[np.isfinite(g)]) for g in grid.T])
    return np.interp(zeta, lv, prof)


def load_profiles():
    """The pipeline's velocity profiles and the fitting window: site -> dict(d, w, sw, H, dist_km), window."""
    ds = xr.open_dataset(paths.VV_PROFILES)
    lf = pd.read_csv(paths.VERTICAL_VELOCITY / "legendre_fits.csv").set_index("site")
    out, reach = {}, []
    for i, site in enumerate(str(s) for s in ds["site"].values):
        depth, w, sw = (ds[k].values[i] for k in ("depth", "w", "sigma_w"))
        H = float(lf.loc[site, "thickness_m"])
        if np.isfinite(depth).sum() >= MIN_SEGMENTS:
            reach.append(np.nanmax(depth) / H if np.isfinite(H) else np.nan)
        # the paper's 75: a fit, at least MIN_SEGMENTS segments, and a record reaching the bottom of the window
        if lf.loc[site, "status"] == "ok" and lf.loc[site, "passes_screen"] and lf.loc[site, "reaches_window"]:
            good = np.isfinite(depth) & np.isfinite(w) & np.isfinite(sw)
            out[site] = dict(d=depth[good], w=w[good], sw=sw[good], H=H, dist_km=float(ds["distance_km"].values[i]),
                             c=lf.loc[site, ["c0", "c1", "c2", "c3", "c4"]].to_numpy(float))
    return out, choose_window(np.array(reach))


def station_table(prof, window, slopes):
    """One row per station: the measured shear amplitude, that of the apparent deflection, and the shear test after
    the correction.  Adds u_rel, alpha and b to ``prof``."""
    urel = u_rel_profiles(prof)
    rows, check = [], []
    for site, p in prof.items():
        if site not in urel:
            raise SystemExit(f"{site} has no modelled velocity profile")
        zeta, ur = urel[site]
        p["u_rel"] = np.interp(1.0 - p["d"] / p["H"], zeta, ur)          # depth d sits at zeta = 1 - d / H
        p["alpha"] = slope_at(p["dist_km"], p["d"] / p["H"], slopes)
        p["b"] = deflection(p["d"], p["u_rel"], p["alpha"], p["w"])
        f0, fb, fc = (fit_profile(p["d"], v, sigma_w=p["sw"], thickness_m=p["H"], degree=4, window=window)
                      for v in (p["w"], p["b"], p["w"] - p["b"]))
        check.append(np.max(np.abs(f0.coefficients - p["c"])))
        rows.append(dict(site=site, distance_km=p["dist_km"], A_s=f0.shear_amplitude, A_s_err=f0.shear_amplitude_err,
                         deflection_A_s=float(np.sqrt(np.sum(fb.coefficients[2:] ** 2))),
                         shear_resolved=bool(f0.shear_significant), corrected_A_s=fc.shear_amplitude,
                         corrected_resolved=bool(fc.shear_significant)))
    print(f"window {window[0]:.3f}-{window[1]:.3f}; {len(rows)} stations; refit reproduces legendre_fits.csv to max "
          f"|dc| = {max(check):.2e} m/yr")
    return pd.DataFrame(rows).sort_values("distance_km")


def beyond_line(d, H, v, sw, window):
    """v minus the degree 0-1 terms of its weighted degree-4 fit, and the degree 2-4 part of that fit."""
    f = fit_profile(d, v, sigma_w=sw, thickness_m=H, degree=4, window=window)
    g = design_matrix(d / H, 4, window)
    return v - g[:, :2] @ f.coefficients[:2], g[:, 2:] @ f.coefficients[2:]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--site", help="station of panel (b); default: steepest layers under the flight")
    args = ap.parse_args()

    sl = pd.read_csv(SLOPES)
    smooth = sl.pivot_table(index="distance_km", columns="zeta", values="slope_smooth_deg", dropna=False)
    offset = sl.groupby("distance_km").track_offset_m.first().dropna()
    km, lv = smooth.index.to_numpy(float), smooth.columns.to_numpy(float)
    slopes = (km, lv, smooth.to_numpy(float))
    prof, window = load_profiles()
    tab = station_table(prof, window, slopes)
    tab["track_offset_m"] = np.interp(tab.distance_km, offset.index, offset)
    # track_offset_m is measured from the line, and LTG and Lake1 are off the line
    tab["under"] = (tab.track_offset_m <= NEAR_M) & tab.site.str.match(r"G\d-")
    tab["ratio"] = tab.deflection_A_s / tab.A_s
    in_win = (lv >= window[0]) & (lv <= window[1])

    # the station of (b): under the flight, the steepest smoothed layers in the window (rms over depth)
    steep = np.array([np.sqrt(np.nanmean(np.array([np.interp(x, km, smooth.to_numpy(float)[:, j])
                                                   for j in np.flatnonzero(in_win)]) ** 2))
                      for x in tab.distance_km])
    tab["slope_rms_deg"] = steep
    site = args.site or tab.site[tab.under].iloc[int(np.argmax(steep[tab.under.to_numpy()]))]
    row = tab.set_index("site").loc[site]
    p = prof[site]
    keep = (p["d"] / p["H"] >= window[0]) & (p["d"] / p["H"] <= window[1])
    H = p["H"]
    d, w, sw, b, alpha, u_rel = (p[k][keep] for k in ("d", "w", "sw", "b", "alpha", "u_rel"))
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
    ax_a.imshow(smooth.to_numpy(float)[:, in_win].T, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest",
                extent=(km[0] - dk / 2, km[-1] + dk / 2, lv[in_win][-1] + dz / 2, lv[in_win][0] - dz / 2),
                zorder=0)
    style.colorbar(fig, plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax, "Layer slope (deg)")
    ax_a.set_ylim(lv[in_win][-1] + dz / 2, lv[in_win][0] - dz / 2)
    # above the frame: the stations
    above = ax_a.get_xaxis_transform()
    ax_a.plot(tab.distance_km, np.full(len(tab), 1.045), ls="none", marker="v", ms=3.0, mew=0, color=style.INK,
              transform=above, clip_on=False, zorder=6)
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
    ax_c.plot(u.distance_km, u.deflection_A_s, ls="none", marker="^", ms=3.2, color=colour, zorder=4)
    ax_c.plot(o.distance_km, o.deflection_A_s, ls="none", marker="^", ms=3.2, mfc="white", mec=colour, mew=0.7,
              zorder=4)
    ax_c.set_yscale("log")
    ax_c.set_ylim(tab.deflection_A_s.min() / 2, (tab.A_s + tab.A_s_err).max() * 6)
    ax_c.minorticks_off()
    ax_c.set_xlim(ax_a.get_xlim())
    ax_c.set_xlabel("Line distance (km)")
    ax_c.set_ylabel(r"Nonlinear amplitude (m yr$^{-1}$)")

    style.panel_letter(ax_a, "a", x=0.022, y=0.86)
    style.panel_letter(ax_b, "b", x=0.115, y=0.92)
    style.panel_letter(ax_c, "c", x=0.055, y=0.92)
    handles = [
        Line2D([], [], ls="none", marker="v", ms=3.0, mew=0, color=style.INK),
        Line2D([], [], ls="none", marker="^", ms=3.2, mfc="white", mec=colour, mew=0.7),
        Line2D([], [], color=style.INK, lw=1.2, marker="D", ms=3.2),
        Line2D([], [], color=colour, lw=1.2, marker="^", ms=3.2),
    ]
    labels = ["ApRES stations", "Offset flight", "Measured signal", "Apparent deflection"]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5 * (0.085 + 0.93), 0.07), ncol=4,
               frameon=False, handlelength=2.6, columnspacing=1.8)
    style.save(fig, paths.FIGURES / "apparent_deflection.png")

    out = dict(
        window=list(window), near_m=NEAR_M,
        panel_b=dict(site=site, distance_km=float(row.distance_km), track_offset_m=float(row.track_offset_m),
                     layer_slope_rms_deg=float(row.slope_rms_deg),
                     layer_slope_range_deg=[float(alpha.min()), float(alpha.max())],
                     u_surface_minus_u_window_bottom_m_yr=float(u_rel[np.argmax(d)]),
                     measured_A_s=float(row.A_s), measured_A_s_err=float(row.A_s_err),
                     deflection_A_s=float(row.deflection_A_s), deflection_over_measured=float(row.ratio),
                     deflection_max_abs_beyond_line_m_yr=float(np.abs(b_dev).max()),
                     measured_fit_max_abs_beyond_line_m_yr=float(np.abs(w_fit).max()),
                     sigma_w_median_m_yr=float(np.median(sw))),
        all=dict(n=int(len(tab)), measured_median=float(tab.A_s.median()),
                 deflection_median=float(tab.deflection_A_s.median()), ratio_median=float(tab.ratio.median()),
                 n_deflection_below_measured=int((tab.ratio < 1).sum()),
                 n_deflection_below_half=int((tab.ratio < 0.5).sum())),
        under_flight=dict(n=int(len(u)), measured_median=float(u.A_s.median()),
                          deflection_median=float(u.deflection_A_s.median()), ratio_median=float(u.ratio.median()),
                          n_deflection_below_measured=int((u.ratio < 1).sum()),
                          n_deflection_below_half=int((u.ratio < 0.5).sum()),
                          n_deflection_below_measured_error=int((u.deflection_A_s < u.A_s_err).sum())),
    )
    out["shear_resolved"] = dict(measured=int(tab.shear_resolved.sum()),
                                 also_after_correction=int((tab.shear_resolved & tab.corrected_resolved).sum()))
    tab.to_csv(OUT / "apparent_deflection_stations.csv", index=False)
    (OUT / "apparent_deflection.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
