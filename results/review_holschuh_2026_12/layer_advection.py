r"""Can sloping englacial layers sliding past the ApRES radar fake the depth dependence of the vertical
strain rate?  Nick Holschuh's measurement-geometry question (email of 2026-12-17), replicated and then
evaluated station by station.

    cd scripts && python ../results/review_holschuh_2026_12/layer_advection.py [--slopes SLOPES.csv]

Geometry.  The radar sits on the surface and moves with the surface ice (its antennas were re-set at poles
that moved with the ice).  An englacial layer is a material surface: at depth d it moves with the ice there,
horizontally at u(d) and vertically at w(d).  Where the ice shears, u(d) < u_s and the layer slides
upstream past the radar, so if it slopes along flow by alpha (positive where it rises downstream relative
to the surface, Nick's convention) the depth of the layer under the radar changes even without vertical
strain.  Following the radar, d(depth)/dt = -(w + (u_s - u(d)) tan alpha), and the radar reads

    w_app(d) = w(d) cos(alpha) + (u_s - u(d)) sin(alpha)                                   (1)

measured along the normal to the layer, its line of sight.  The first term is the projection (second order
in alpha); the second, the advection of sloping layers, is first order and dominates.  The pipeline
references w to the shallowest coherent segment d0, so the error in the profile it fits is
b(d) = [w_app(d) - w(d)] - [w_app(d0) - w(d0)].  A third, smaller effect, that the specular point sits
d tan(alpha) off nadir and samples w there, is d tan(alpha) dw/dx: below 0.03 m/yr for alpha < 1.5 deg,
d < 1000 m and |dw/dx| < 1e-3 /yr, and left out.

Part A replicates Nick's synthetic (true w linear from 0 at 0.1 H to -4 m/yr at 0.5 H, alpha up to 1.5 deg):
the apparent motion is smaller than the true one where alpha > 0, by an amount growing with depth (larger
for alpha < 0, the sign flips with the slope).

Part B bounds the effect at every fitted station.  u_s - u(d) is the hybrid MAP's along-flow shear at the
station (results/paper/velocity_profiles_apres.npz, paper_extract_velocity_profiles.py), which is linear in
depth (vertical degree 1) and so larger in the upper column than Glen's law would make it.  With no layer
slopes given, alpha is an envelope: (i) constant +/-1.5 deg, (ii) growing linearly with depth from 0 at the
surface to +/-1.5 deg at the bottom of the window, the largest slopes Nick finds along the line.  With
--slopes (columns distance_km, zeta, slope_deg: real layer slopes relative to the surface along the line),
alpha is interpolated at each station instead.  Each bias profile is projected on the paper's basis
(apres.legendre.fit_profile, same window, weights and degree) and its degree 2-4 amplitude compared with
the measured shear amplitude A_s; the corrected profiles w - b are refitted with the paper's shear test.

Writes layer_advection.{json,png,pdf} and layer_advection_stations.csv next to this script
(layer_advection_radar.* with --slopes).

Figure (the paper's figure style, scripts/figures/style.py; laid out as fig05_legendre.py), for a caption:
(a) Nick's synthetic: the true vertical velocity w and the w a radar riding the surface reads past layers
sloping 1.5 deg along flow, for shear linear in depth (the hybrid model's) and for Glen (n = 3) shear, each
with 20 m/yr between surface and bed; solid lines with filled symbols where the layers rise downstream,
dashed lines with open symbols where they fall; (b) apparent minus true w in the same four cases; (c) along
the ApRES line, the measured shear amplitude A_s (degrees 2-4, with its 1 sigma error; a lower bar that
would pass zero is cut short on the log axis) against the degree 2-4 amplitude of the layer-advection bias
b at the same station, from the hybrid MAP's shear and the slope envelope growing to +1.5 deg at the bottom
of the window, or the radar slopes with --slopes.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "figures")]
import matplotlib                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                         # noqa: E402
from matplotlib.lines import Line2D                     # noqa: E402

import style                                            # noqa: E402
from apres.legendre import fit_profile                  # noqa: E402
from fit_legendre import choose_window                  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd().parent
PIPE = Path("/media/andrew/wd1/projects/thwaites_ApRES/results/vertical_velocity")
ALPHA_MAX = 1.5                                         # deg, the largest layer slope Nick finds along the line
MIN_SEGMENTS = 100                                      # the paper's screen (fit_legendre.py default)
OPEN = dict(ls="--", mfc="white", mew=0.7)              # the second of a pair: dashed line, open markers
BLANK = Line2D([], [], ls="none", label=" ")            # keeps a legend group in its own column


def bias(d, u_rel, alpha_deg, w=None, down=False):
    """[w_app - w](d) of equation (1), w positive upward; with w given, including the cos(alpha) projection.
    down=True gives it for a w positive downward, the pipeline's convention (see main)."""
    a = np.radians(alpha_deg)
    out = u_rel * np.sin(a) * (-1.0 if down else 1.0)
    if w is not None:
        out = out + w * (np.cos(a) - 1.0)
    return out


def part_a():
    """Nick's synthetic: H = 2000 m, w linear from 0 at 0.1 H to -4 m/yr at 0.5 H, alpha = 1.5 deg."""
    H, rel = 2000.0, np.linspace(0.1, 0.5, 81)
    d = rel * H
    w = -4.0 * (rel - 0.1) / 0.4
    cases = {}
    # shear of the hybrid MAP's kind (linear in depth) and of Glen's law (n = 3, (d/H)^4), each scaled so
    # that the surface-to-bed speed difference is 20 m/yr, about 5% of the surface speed along the line
    for name, shape in (("linear shear (hybrid model)", rel), ("Glen n = 3 shear", rel ** 4)):
        u_rel = 20.0 * shape
        for a in (ALPHA_MAX, -ALPHA_MAX):
            b = bias(d, u_rel, a, w)
            b = b - b[0]
            cases[f"{name}, alpha {a:+.1f} deg"] = dict(rel=rel, w=w, w_app=w + b, diff=b)
    return cases


def u_rel_profiles(names):
    """Along-flow u_s - u(zeta) at each station from the hybrid MAP (zeta = 0 bed, 1 surface)."""
    z = np.load(ROOT / "results" / "paper" / "velocity_profiles_apres.npz")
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


def slope_profile(dist_km, d, H, slopes, window):
    """alpha(d) at a station: the envelopes, or real slopes interpolated in distance and zeta."""
    zb = d / H
    if slopes is None:
        return {"const": np.full_like(d, ALPHA_MAX), "linear": ALPHA_MAX * zb / window[1]}
    # slopes: (distances, zeta levels, slope grid[distance, level]), the 1 km smoothed radar slopes; at the
    # station's distance on each level (linear, skipping incoherent bins), then linear in zeta between levels
    dk, lv, grid = slopes
    prof = np.array([np.interp(dist_km, dk[np.isfinite(grid[:, j])], grid[np.isfinite(grid[:, j]), j])
                     for j in range(len(lv))])
    return {"radar": np.interp(zb, lv, prof)}


def figure(tab, stem):
    """The figure of the module docstring, in the paper's style: two profile panels and the line."""
    style.use_paper_style()
    fig, axs = plt.subplots(
        1, 3, figsize=(style.TWO_COL, 0.40 * style.TWO_COL),
        gridspec_kw={"width_ratios": (1, 1, 1.55), "wspace": 0.33, "top": 0.96, "bottom": 0.34,
                     "left": 0.07, "right": 0.99},
    )
    for ax in axs:
        style.grid(ax)

    # (a), (b) Nick's synthetic.  Colour and marker name the shear profile, in the fixed series order; the
    # sign of the layer slope is a solid line with filled markers against a dashed one with open markers.
    cases = part_a()
    true = next(iter(cases.values()))
    every = len(true["rel"]) // 4                           # four markers on a curve
    handles = [Line2D([], [], color=style.INK, lw=0.8, label="true $w$")]
    for k, (name, label) in enumerate((("linear shear (hybrid model)", "apparent, linear shear (hybrid model)"),
                                       ("Glen n = 3 shear", "apparent, Glen ($n$ = 3) shear"))):
        colour, marker = style.CATEGORICAL[k], style.MARKERS[k]
        for j, (alpha, look) in enumerate(((ALPHA_MAX, {}), (-ALPHA_MAX, OPEN))):
            c = cases[f"{name}, alpha {alpha:+.1f} deg"]
            # the curves all but coincide in (a): each takes its markers a quarter step after the one
            # before, and none at the ends, where a marker would sit on the frame
            marks = list(range((2 * k + j + 1) * every // 4, len(c["rel"]) - every // 4, every))
            for ax, x in ((axs[0], c["w_app"]), (axs[1], c["diff"])):
                # the line under the true w, its markers over it
                ax.plot(x, c["rel"], color=colour, ls=look.get("ls", "-"), zorder=2)
                ax.plot(x, c["rel"], color=colour, marker=marker, markevery=marks, **{**look, "ls": "none"},
                        zorder=4)
        handles.append(Line2D([], [], color=colour, marker=marker, label=label))
    axs[0].plot(true["w"], true["rel"], color=style.INK, lw=0.8, zorder=3)
    axs[1].axvline(0.0, color=style.INK_MUTED, lw=0.6, zorder=1)
    for ax in axs[:2]:
        ax.set_ylim(true["rel"].max(), true["rel"].min())
        ax.set_yticks(np.linspace(0.1, 0.5, 5))
    axs[0].set_xlabel(r"$w$ (m yr$^{-1}$)")
    axs[0].set_ylabel(r"$\zeta$ = depth / $H$")
    axs[1].set_xlabel(r"Apparent $-$ true $w$ (m yr$^{-1}$)")
    axs[1].set_ylabel(r"$\zeta$")
    handles += [Line2D([], [], color=style.INK_MUTED, marker="o",
                       label=f"layers rising downstream, {ALPHA_MAX:.1f}\N{DEGREE SIGN}"),
                Line2D([], [], color=style.INK_MUTED, marker="o", **OPEN,
                       label=f"layers falling downstream, {ALPHA_MAX:.1f}\N{DEGREE SIGN}"),
                BLANK]

    # (c) the measured shear amplitude against what the layer-advection bias would fake, station by station
    ax = axs[2]
    d0 = tab.sort_values("distance_km")
    radar = "bias_A_s_radar" in d0
    fake = d0["bias_A_s_radar" if radar else "bias_A_s_linear+"]
    lower = np.minimum(d0.A_s_err, 0.9 * d0.A_s)            # a log axis cannot show an error bar below zero
    colour, marker = style.CATEGORICAL[2], style.MARKERS[2]
    # The triangles go over the diamonds.  They are the narrower marker, so both still show where the two
    # amplitudes meet; under the diamonds, the triangles of the stations that matter most would all but vanish.
    ax.errorbar(d0.distance_km, d0.A_s, yerr=[lower, d0.A_s_err], fmt="none", ecolor="0.55", elinewidth=0.5,
                capsize=0, zorder=2)
    ax.plot(d0.distance_km, d0.A_s, ls="none", marker="D", ms=3.2, color=style.INK, zorder=3)
    ax.plot(d0.distance_km, fake, ls="none", marker=marker, ms=3.2, color=colour, zorder=4)
    ax.set_yscale("log")
    # Headroom above the largest amplitude keeps the panel letter clear of the points.
    ax.set_ylim(min(fake.min(), (d0.A_s - lower).min()) / 2, max(fake.max(), (d0.A_s + d0.A_s_err).max()) * 12)
    ax.margins(x=0.03)
    ax.set_xlabel("Distance along the ApRES line (km)")
    ax.set_ylabel(r"Degree 2-4 amplitude (m yr$^{-1}$)")
    handles += [Line2D([], [], ls="none", marker="D", ms=3.2, color=style.INK, label=r"measured $A_\mathrm{s}$"),
                Line2D([], [], ls="none", marker=marker, ms=3.2, color=colour,
                       label="layer-advection bias, " + ("radar slopes" if radar else
                                                         f"slopes up to {ALPHA_MAX:.1f}\N{DEGREE SIGN}"))]

    # One baseline for the three x labels.  Matplotlib hangs a label by its top, which sets the two with a
    # superscript lower than the third; hung by the baseline instead, 0.68 em (the ascender of the text font)
    # further down, the label without a superscript stays where it was and the others join it.
    for ax in axs:
        ax.xaxis.label.set_verticalalignment("baseline")
        ax.xaxis.labelpad += 0.68 * style.FS_LABEL

    # The letter sits the same distance from the corner in the narrow panels and in the wide one.
    for ax, letter in zip(axs, "abc"):
        style.panel_letter(ax, letter, x=0.13 * axs[0].get_position().width / ax.get_position().width, y=0.92)
    # One legend, filled by column: the series, the two slope signs, panel (c).
    style.bottom_legend(fig, handles, ncol=3, y=0.15, frameon=False, center_on=axs)
    style.save(fig, HERE / f"{stem}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--slopes", type=Path, help="CSV of real layer slopes: distance_km, zeta, slope_deg")
    args = ap.parse_args()
    slopes = None
    if args.slopes:
        tab = pd.read_csv(args.slopes)
        col = "slope_smooth_deg" if "slope_smooth_deg" in tab else "slope_deg"
        g = tab.pivot_table(index="distance_km", columns="zeta", values=col, dropna=False)
        slopes = (g.index.to_numpy(float), g.columns.to_numpy(float), g.to_numpy(float))
        print(f"layer slopes from {args.slopes.name} ({col}): {len(g.index)} distances x {len(g.columns)} levels")

    ds = xr.open_dataset(PIPE / "profiles.nc")
    lf = pd.read_csv(PIPE / "legendre_fits.csv").set_index("site")
    sites = [str(s) for s in ds["site"].values]
    depth, w_all, sw_all = ds["depth"].values, ds["w"].values, ds["sigma_w"].values
    dist = ds["distance_km"].values
    H = lf.loc[sites, "thickness_m"].to_numpy(float)
    n_seg = np.array([int(np.isfinite(depth[i]).sum()) for i in range(len(sites))])
    zeta_max = np.array([np.nanmax(depth[i]) / H[i] if np.isfinite(H[i]) else np.nan for i in range(len(sites))])
    window = choose_window(zeta_max[n_seg >= MIN_SEGMENTS])
    urel = u_rel_profiles(sites)

    rows, check = [], []
    for i, s in enumerate(sites):
        # the paper's 75: a fit, at least MIN_SEGMENTS segments, and a record reaching the bottom of the window
        if not (lf.loc[s, "status"] == "ok" and lf.loc[s, "passes_screen"] and lf.loc[s, "reaches_window"]):
            continue
        if s not in urel:
            raise SystemExit(f"{s} has no modelled velocity profile")
        good = np.isfinite(depth[i]) & np.isfinite(w_all[i]) & np.isfinite(sw_all[i])
        d, w, sw = depth[i][good], w_all[i][good], sw_all[i][good]
        fit0 = fit_profile(d, w, sigma_w=sw, thickness_m=H[i], degree=4, window=window)
        check.append(np.max(np.abs(fit0.coefficients - lf.loc[s, ["c0", "c1", "c2", "c3", "c4"]].to_numpy(float))))
        zeta, ur = urel[s]
        u_rel = np.interp(1.0 - d / H[i], zeta, ur)        # depth d sits at zeta = 1 - d / H
        rec = dict(site=s, distance_km=float(dist[i]), A_s=fit0.shear_amplitude, A_s_err=fit0.shear_amplitude_err,
                   A_p=fit0.plug_amplitude, shear_resolved=bool(fit0.shear_significant),
                   u_rel_window_bottom=float(np.interp(window[1], d / H[i], u_rel)))
        for key, alpha in slope_profile(dist[i], d, H[i], slopes, window).items():
            for sign in (+1, -1) if slopes is None else (+1,):
                # profiles.nc's w is positive downward: its dw/d(depth) is the strain rate with the sign of
                # the product Fig. S4 compares with the model (depth_gradient_test.py checks this)
                b = bias(d, u_rel, sign * alpha, w, down=True)
                b = b - b[np.argmin(d)]                      # referenced to the shallowest segment
                fb = fit_profile(d, b, sigma_w=sw, thickness_m=H[i], degree=4, window=window)
                fc = fit_profile(d, w - b, sigma_w=sw, thickness_m=H[i], degree=4, window=window)
                tag = f"{key}{'+' if sign > 0 else '-'}" if slopes is None else key
                rec[f"bias_A_s_{tag}"] = float(np.sqrt(np.sum(fb.coefficients[2:] ** 2)))
                rec[f"bias_rms_{tag}"] = float(np.sqrt(np.mean(b ** 2)))
                rec[f"corrected_A_s_{tag}"] = fc.shear_amplitude
                rec[f"corrected_resolved_{tag}"] = bool(fc.shear_significant)
        rows.append(rec)
    tab = pd.DataFrame(rows)
    print(f"window {window[0]:.3f}-{window[1]:.3f}; {len(tab)} stations; refit reproduces legendre_fits.csv "
          f"to max |dc| = {max(check):.2e} m/yr")
    tags = [c.removeprefix("bias_A_s_") for c in tab.columns if c.startswith("bias_A_s_")]
    summary = {"window": list(window), "n_stations": int(len(tab)), "n_resolved": int(tab.shear_resolved.sum()),
               "u_rel_window_bottom_m_per_yr": {"median": float(tab.u_rel_window_bottom.median()),
                                                "max": float(tab.u_rel_window_bottom.max())},
               "measured_A_s_median": float(tab.A_s.median())}
    for t in tags:
        ratio = tab[f"bias_A_s_{t}"] / tab.A_s
        summary[t] = {"bias_A_s_median": float(tab[f"bias_A_s_{t}"].median()),
                      "bias_A_s_max": float(tab[f"bias_A_s_{t}"].max()),
                      "bias_over_measured_median": float(ratio.median()),
                      "bias_over_measured_max": float(ratio.max()),
                      "n_resolved_after_correction": int(tab[f"corrected_resolved_{t}"].sum())}
        print(f"  alpha {t:8s}: bias degree 2-4 amplitude median {tab[f'bias_A_s_{t}'].median():.4f}, "
              f"max {tab[f'bias_A_s_{t}'].max():.4f} m/yr ({100 * ratio.median():.1f}% of the measured A_s "
              f"at the median station, at most {100 * ratio.max():.0f}%); shear still resolved at "
              f"{int(tab[f'corrected_resolved_{t}'].sum())} of {int(tab.shear_resolved.sum())}")
    print(f"  u_s - u at the bottom of the window (hybrid MAP): median {tab.u_rel_window_bottom.median():.1f}, "
          f"max {tab.u_rel_window_bottom.max():.1f} m/yr; measured A_s median {tab.A_s.median():.3f} m/yr")
    stem = "layer_advection_radar" if slopes is not None else "layer_advection"
    tab.to_csv(HERE / f"{stem}_stations.csv", index=False)
    (HERE / f"{stem}.json").write_text(json.dumps(summary, indent=1))
    figure(tab, stem)


if __name__ == "__main__":
    main()
