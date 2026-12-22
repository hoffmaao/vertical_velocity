"""Englacial layer slopes along the ApRES line from the CReSIS radar sounder (Nick Holschuh's figure 3,
nick_figures/3_layer_slopes_20191226_01.png), from the echograms themselves.

    cd scripts && python -I ../results/review_holschuh_2026_12/radar_layer_slopes.py

Data: the 2019-12-26 and 2019-12-27 BAS Twin Otter flights of the CReSIS radar depth sounder along the line
(season 2019_Antarctica_TObas, segments 20191226_01 frames 001-003, 20191227_01 frame 018), processed by
Nick Holschuh (CSARP_standard_ndh, SAR-focused, on the CReSIS server), copied to
data/external/cresis_2019_Antarctica_TObas/.  20191226_01 follows the whole line; 20191227_01 repeats 47-68 km.

Method (Nick used the delay-Doppler spectrum; this estimates the same slope from the image): each trace is
put on depth below the surface (radio-wave speed c / sqrt(3.15)) and onto the along-line distance of the
ApRES stations (traces within 2 km of the line and alongside it: traces beyond either end station are left
out), averaged into 50 m bins along the line, on a 2 m depth grid.
The local layer orientation is the structure tensor of the depth-high-passed log power (Gaussian windows
500 m along the line, 30 m in depth): slope d(depth)/ds = -J_sd / J_dd, kept where the layering is coherent
(coherence above 0.3).  Slope relative to the surface (depth is measured from it), positive where the layer
rises downstream, as in Nick's figure.  Thickness H at each distance is interpolated from the ApRES stations
(the paper's H) to give zeta = depth / H.

Writes radar_layer_slopes.{png,pdf}, radar_layer_slopes_<segment>.csv (distance_km, zeta, depth_m,
slope_deg, coherence) and radar_layer_slopes.json (slopes at 0.15, 0.30, 0.45 H; agreement of the two flights).

Figure (the paper's figure style, scripts/figures/style.py; laid out as fig02_section.py), for a caption:
(a) the 20191226_01 echogram, return power with its depth trend removed (the field the slopes are estimated
from); (b) layer slope relative to the surface, positive where the layer rises downstream, blank where the
layering is incoherent or below the bed (dashed line, the ApRES thickness); solid lines in (a) and (b) bound
the ApRES fitting window, 0.06-0.48 H; (c) the slope at three relative depths smoothed over 1 km, lines with
filled symbols for 20191226_01, open symbols for the repeat flight 20191227_01.
"""
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from pyproj import Transformer
from scipy.ndimage import gaussian_filter, gaussian_filter1d

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "figures")]
import matplotlib                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                         # noqa: E402
from matplotlib.colors import Normalize                 # noqa: E402
from matplotlib.lines import Line2D                     # noqa: E402

import figstyle as fs                                   # noqa: E402
import style                                            # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd().parent
RADAR = ROOT / "data" / "external" / "cresis_2019_Antarctica_TObas" / "CSARP_standard_ndh"
PAIRS = Path("/media/andrew/wd1/projects/thwaites_ApRES/results/sites/repeat_pairs.csv")
FITS = Path("/media/andrew/wd1/projects/thwaites_ApRES/results/vertical_velocity/legendre_fits.csv")
SEGMENTS = {"20191226_01": ("001", "002", "003"), "20191227_01": ("018",)}
C_ICE = 299792458.0 / np.sqrt(3.15)
DS, DZ = 50.0, 2.0                                      # m, along the line and in depth
SIG_S, SIG_Z, HP_Z = 500.0, 30.0, 40.0                  # m: tensor windows, depth high-pass
COHERENCE_MIN = 0.3
SMOOTH_KM = 1.0                                         # Gaussian sigma along the line for the station slopes
ZETAS = (0.15, 0.30, 0.45)
WINDOW = (0.060, 0.476)
ON_LINE_KM = 0.5                                        # stations farther from the line are not on it

# figure layout, inches (fig02_section.py's)
ROW_SECTION_IN, ROW_SLOPE_IN = 1.65, 1.45
GAP_IN, TOP_IN, BOTTOM_IN, LEGEND_IN = 0.15, 0.14, 0.42, 0.26
SPAN_PAD_KM = 1.0
POWER_LIM_DB, SLOPE_LIM_DEG = 5.0, 1.25                 # colour limits, ten bands each


def line():
    """ApRES stations on the line, in line order: x, y, distance (km), +1 if distance grows downstream, H."""
    rows = sorted(csv.DictReader(open(PAIRS)), key=lambda r: float(r["distance_km"]))
    # the flow direction, from the stations with a velocity in the table (three, flowing the same way)
    flow = np.nanmean([[float(r["vx_m_yr"] or "nan"), float(r["vy_m_yr"] or "nan")] for r in rows], axis=0)
    # the flights follow the main line: a station off it (LTG, 1.6 km) would put a detour in the path
    rows = [r for r in rows if float(r["offline_km"] or 0) < ON_LINE_KM]
    xy = np.array([[float(r["x_ps_m"]), float(r["y_ps_m"])] for r in rows])
    dist = np.array([float(r["distance_km"]) for r in rows])
    downstream = float(np.sign((xy[-1] - xy[0]) @ flow))
    if downstream == 0:
        raise SystemExit("no flow direction: the site table has no velocity")
    H = {}
    for r in csv.DictReader(open(FITS)):
        if r["thickness_m"]:
            H[r["site"]] = float(r["thickness_m"])
    hh = np.array([H.get(r["site"], np.nan) for r in rows])
    ok = np.isfinite(hh)
    return xy, dist, downstream, (dist[ok], hh[ok])


def project(px, py, xy, dist):
    """Along-line distance (km) and offset (m) of points on the station polyline, and whether each point
    lies beyond an end of the line (nearest to an end station, on the far side of it)."""
    p = np.c_[px, py]
    best_s, best_d = np.full(len(p), np.nan), np.full(len(p), np.inf)
    beyond = np.zeros(len(p), bool)
    segs = [i for i in range(len(xy) - 1) if np.any(xy[i + 1] != xy[i])]
    for i in segs:
        a, b = xy[i], xy[i + 1]
        ab = b - a
        raw = ((p - a) @ ab) / (ab @ ab)
        t = np.clip(raw, 0, 1)
        q = a + t[:, None] * ab
        d = np.linalg.norm(p - q, axis=1)
        s = dist[i] + t * (dist[i + 1] - dist[i])
        better = d < best_d
        best_d[better], best_s[better] = d[better], s[better]
        past = (raw < 0) if i == segs[0] else (raw > 1) if i == segs[-1] else np.zeros(len(p), bool)
        beyond[better] = past[better]
    return best_s, best_d, beyond


def section(seg, frames, xy, dist):
    """Log power on (along-line distance, depth below the surface), 50 m x 2 m bins, the distance of the
    traces from the line (m) and the number of traces within 2 km of the line left out because they lie
    beyond one of its ends."""
    T = Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True)
    s_all, P_all, off_all, z_grid = [], [], [], np.arange(0.0, 3000.0, DZ)
    n_beyond = 0
    for fr in frames:
        with h5py.File(RADAR / seg / f"Data_{seg}_{fr}.mat", "r") as f:
            data = f["Data"][()]                         # traces x fast-time samples (MATLAB order transposed)
            t = f["Time"][()].ravel()
            surf = f["Surface"][()].ravel()
            lat, lon = f["Latitude"][()].ravel(), f["Longitude"][()].ravel()
        x, y = T.transform(lon, lat)
        s_km, off, beyond = project(x, y, xy, dist)
        near = (off < 2e3) & np.isfinite(surf)
        keep = near & ~beyond                           # traces past the end stations are not alongside the line
        n_beyond += int((near & beyond).sum())
        for k in np.flatnonzero(keep):
            depth = (t - surf[k]) * C_ICE / 2.0
            ok = depth >= 0
            if ok.sum() < 10:
                continue
            pdb = 10 * np.log10(np.maximum(data[k, ok], 1e-30))
            P_all.append(np.interp(z_grid, depth[ok], pdb, left=np.nan, right=np.nan))
            s_all.append(s_km[k] * 1e3)
            off_all.append(off[k])
    s_all, P_all = np.array(s_all), np.array(P_all)
    edges = np.arange(np.floor(s_all.min() / DS) * DS, s_all.max() + DS, DS)
    idx = np.digitize(s_all, edges) - 1
    s_grid = 0.5 * (edges[:-1] + edges[1:])
    P = np.full((len(s_grid), len(z_grid)), np.nan)
    for i in range(len(s_grid)):
        linear = 10 ** (P_all[idx == i] / 10)
        n = np.isfinite(linear).sum(axis=0)
        P[i, n > 0] = 10 * np.log10(np.nansum(linear, axis=0)[n > 0] / n[n > 0])
    return s_grid, z_grid, P, np.array(off_all), n_beyond


def nan_smooth(v, sigma):
    """Gaussian smoothing along axis 0 that ignores NaN (normalized convolution); NaN stays NaN."""
    ok = np.isfinite(v)
    num = gaussian_filter1d(np.where(ok, v, 0.0), sigma, axis=0)
    den = gaussian_filter1d(ok.astype(float), sigma, axis=0)
    out = num / np.maximum(den, 1e-12)
    out[~ok] = np.nan
    return out


def layering(P):
    """Log power with its depth trend removed: the layering without the attenuation."""
    I = np.where(np.isfinite(P), P, np.nanmean(P))
    return I - gaussian_filter1d(I, HP_Z / DZ, axis=1)


def at_level(a, z, H, zeta):
    """A section a(s, z) read along the relative depth zeta = z / H(s)."""
    return np.array([np.interp(zeta * H[i], z, a[i]) for i in range(len(H))])


def slopes(s, z, P):
    """Structure-tensor layer slope (deg, positive rising in +s, relative to the surface) and coherence."""
    I = layering(P)
    Is = np.gradient(I, DS, axis=0)
    Iz = np.gradient(I, DZ, axis=1)
    sig = (SIG_S / DS, SIG_Z / DZ)
    Jss, Jzz, Jsz = (gaussian_filter(a, sig) for a in (Is * Is, Iz * Iz, Is * Iz))
    dz_ds = -Jsz / np.maximum(Jzz, 1e-30)               # the layer satisfies Is + Iz dz/ds = 0
    tr, det = Jss + Jzz, Jss * Jzz - Jsz ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    l1, l2 = tr / 2 + disc, tr / 2 - disc
    coh = ((l1 - l2) / np.maximum(l1 + l2, 1e-30)) ** 2
    alpha = np.degrees(np.arctan(-dz_ds))               # depth decreasing in +s = rising in +s
    alpha[~np.isfinite(P)] = np.nan
    return alpha, coh


def main():
    xy, dist, downstream, (dH, hH) = line()
    print(f"distance along the line grows {'down' if downstream > 0 else 'up'}stream")
    out, secs = {}, {}
    for seg, frames in SEGMENTS.items():
        s, z, P, off, n_beyond = section(seg, frames, xy, dist)
        a, coh = slopes(s, z, P)
        a = a * downstream                              # positive = rises downstream
        a[coh < COHERENCE_MIN] = np.nan
        H = np.interp(s / 1e3, dH, hH)
        secs[seg] = (s, z, P, a, H)
        zetas = np.round(np.arange(0.05, 0.501, 0.01), 2)
        grid = np.array([[np.interp(zeta * H[i], z, a[i]) for zeta in zetas] for i in range(len(s))])
        cgrid = np.array([[np.interp(zeta * H[i], z, coh[i]) for zeta in zetas] for i in range(len(s))])
        smooth = nan_smooth(grid, SMOOTH_KM * 1e3 / DS)
        rows = [(s[i] / 1e3, zetas[j], zetas[j] * H[i], grid[i, j], smooth[i, j], cgrid[i, j])
                for i in range(len(s)) for j in range(len(zetas))]
        with open(HERE / f"radar_layer_slopes_{seg}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["distance_km", "zeta", "depth_m", "slope_deg", "slope_smooth_deg", "coherence"])
            fmt = lambda v: "" if not np.isfinite(v) else f"{v:.3f}"          # noqa: E731
            w.writerows([(f"{r[0]:.3f}", f"{r[1]:.2f}", f"{r[2]:.1f}", fmt(r[3]), fmt(r[4]), f"{r[5]:.3f}")
                         for r in rows])
        arr = np.array(rows, float)
        win = (arr[:, 1] >= WINDOW[0]) & (arr[:, 1] <= WINDOW[1]) & np.isfinite(arr[:, 3])
        out[seg] = {"distance_km": [float(s.min() / 1e3), float(s.max() / 1e3)],
                    "trace_offset_from_line_m": {"median": float(np.median(off)), "max": float(off.max())},
                    "traces_used": int(len(off)), "traces_beyond_ends_left_out": n_beyond,
                    "abs_slope_in_window_deg": {"median": float(np.median(np.abs(arr[win, 3]))),
                                                "p95": float(np.percentile(np.abs(arr[win, 3]), 95)),
                                                "max": float(np.abs(arr[win, 3]).max())},
                    "valid_fraction_in_window": float(win.sum() / ((arr[:, 1] >= WINDOW[0]) & (arr[:, 1] <= WINDOW[1])).sum())}
        print(f"{seg}: {s.min() / 1e3:.1f}-{s.max() / 1e3:.1f} km; |slope| in the ApRES window median "
              f"{out[seg]['abs_slope_in_window_deg']['median']:.2f}, 95th percentile "
              f"{out[seg]['abs_slope_in_window_deg']['p95']:.2f}, max {out[seg]['abs_slope_in_window_deg']['max']:.2f} deg "
              f"({100 * out[seg]['valid_fraction_in_window']:.0f}% of the window coherent); traces "
              f"{np.median(off):.0f} m from the line at the median, at most {off.max():.0f} m")
    # the two flights where they overlap
    (s1, z1, _, a1, H1), (s2, z2, _, a2, H2) = secs["20191226_01"], secs["20191227_01"]
    comp = {}
    smooth = SMOOTH_KM * 1e3 / DS
    for zeta in ZETAS:
        v1, v2 = at_level(a1, z1, H1, zeta), at_level(a2, z2, H2, zeta)
        rec = {}
        for tag, (p, q) in (("", (v1, v2)), ("_smooth", (nan_smooth(v1[:, None], smooth)[:, 0],
                                                         nan_smooth(v2[:, None], smooth)[:, 0]))):
            pi = np.interp(s2, s1, p)
            ok = np.isfinite(pi) & np.isfinite(q)
            rec[f"n{tag}"] = int(ok.sum())
            rec[f"r{tag}"] = float(np.corrcoef(pi[ok], q[ok])[0, 1]) if ok.sum() > 3 else None
            rec[f"rms_diff{tag}_deg"] = float(np.sqrt(np.mean((pi[ok] - q[ok]) ** 2))) if ok.any() else None
        comp[f"{zeta:.2f}"] = rec
    out["repeat_flight_agreement"] = comp
    for k, v in comp.items():
        print(f"the two flights at {k} H on their overlap: r {v['r']:.2f}, rms difference {v['rms_diff_deg']:.2f} deg "
              f"per {DS:.0f} m bin; r {v['r_smooth']:.2f}, {v['rms_diff_smooth_deg']:.2f} deg smoothed over "
              f"{SMOOTH_KM:g} km")
    (HERE / "radar_layer_slopes.json").write_text(json.dumps(out, indent=1))

    figure(secs, downstream)


def figure(secs, downstream):
    """Nick's layout in the paper's style: echogram, slope section, slopes at three relative depths.
    ``downstream`` is +1 where distance along the line grows downstream, -1 where it grows upstream."""
    s, z, P, a, H = secs["20191226_01"]
    s2, z2, _, a2, H2 = secs["20191227_01"]
    km = s / 1e3
    style.use_paper_style()
    rows = np.array([ROW_SECTION_IN, ROW_SECTION_IN, ROW_SLOPE_IN])
    height = TOP_IN + rows.sum() + GAP_IN * (len(rows) - 1) + BOTTOM_IN + LEGEND_IN
    fig = plt.figure(figsize=(style.TWO_COL, height))
    gs = fig.add_gridspec(len(rows), 2, width_ratios=[1.0, 0.018], height_ratios=rows, wspace=0.03,
                          hspace=GAP_IN / rows.mean(), left=0.08, right=0.92,
                          top=1 - TOP_IN / height, bottom=(BOTTOM_IN + LEGEND_IN) / height)
    axs = [fig.add_subplot(gs[0, 0])]
    axs += [fig.add_subplot(gs[k, 0], sharex=axs[0]) for k in (1, 2)]
    caxs = [fig.add_subplot(gs[k, 1]) for k in (0, 1)]

    # sections on depth below the surface; the white band above it carries the panel letter
    extent = (km[0] - DS / 2e3, km[-1] + DS / 2e3, z[-1] + DZ / 2, z[0] - DZ / 2)
    deepest = 1.05 * np.nanmax(H)
    in_ice = z[None, :] <= H[:, None]
    cmap_p, norm_p = style.discrete("power", Normalize(-POWER_LIM_DB, POWER_LIM_DB))
    axs[0].imshow(np.where(np.isfinite(P), layering(P), np.nan).T, extent=extent, aspect="auto", cmap=cmap_p,
                  norm=norm_p, interpolation="antialiased", interpolation_stage="data", zorder=0)
    style.colorbar(fig, plt.cm.ScalarMappable(norm=norm_p, cmap=cmap_p), caxs[0], "Detrended power (dB)")
    cmap_a, norm_a = style.discrete("gradient", Normalize(-SLOPE_LIM_DEG, SLOPE_LIM_DEG))
    axs[1].imshow(np.where(in_ice, a, np.nan).T, extent=extent, aspect="auto", cmap=cmap_a, norm=norm_a,
                  interpolation="nearest", zorder=0)
    style.colorbar(fig, plt.cm.ScalarMappable(norm=norm_a, cmap=cmap_a), caxs[1], "Layer slope (deg)")
    axs[1].plot(km, H, color=style.COLOR_BED_BEDMACHINE, lw=0.9, ls=(0, (3, 2)), zorder=5)
    for ax, halo in zip(axs[:2], (fs.HALO_LIGHT, None)):
        for zeta in WINDOW:
            ax.plot(km, zeta * H, color=style.INK, lw=0.8, path_effects=halo, zorder=5)
        ax.set_ylabel("Depth (m)")
        ax.set_ylim(deepest, -0.19 * deepest)
        ax.set_yticks(np.arange(0.0, deepest, 500.0))
        ax.tick_params(labelbottom=False)

    # slopes along three relative depths: colour and marker by depth, filled on a line for the flight of
    # the sections, open for the repeat flight
    ax = axs[2]
    style.grid(ax)
    ax.axhline(0.0, color=style.INK_MUTED, lw=0.6, zorder=1)
    smooth = SMOOTH_KM * 1e3 / DS
    every, every2 = int(round(5e3 / DS)), int(round(1e3 / DS))
    handles, drawn = [], []
    for k, zeta in enumerate(ZETAS):
        colour, marker = style.CATEGORICAL[k], style.MARKERS[k]
        v1 = nan_smooth(at_level(a, z, H, zeta)[:, None], smooth)[:, 0]
        v2 = nan_smooth(at_level(a2, z2, H2, zeta)[:, None], smooth)[:, 0]
        ax.plot(km, v1, color=colour, marker=marker, markevery=(k * every // len(ZETAS), every), zorder=3)
        ax.plot(s2[::every2] / 1e3, v2[::every2], ls="none", marker=marker, ms=3.2, mfc="white", mec=colour,
                mew=0.7, zorder=2.5)
        handles.append(Line2D([], [], color=colour, marker=marker, label=rf"$\zeta$ = {zeta:.2f}"))
        drawn += [v1, v2]
    lo, hi = np.nanmin(np.concatenate(drawn)), np.nanmax(np.concatenate(drawn))
    ax.set_ylim(lo - 0.06 * (hi - lo), hi + 0.32 * (hi - lo))      # room above the curves for the panel letter
    ax.set_ylabel("Layer slope (deg)")
    ax.set_xlabel("Distance along the ApRES line (km)")
    axs[0].margins(x=0.01)
    axs[0].set_xlim(km[0] - SPAN_PAD_KM, km[-1] + SPAN_PAD_KM)
    for ax, letter in zip(axs, "abc"):
        style.panel_letter(ax, letter, x=0.03, y=0.91)
    # the way the ice flows, in the band above the surface: the arrow runs from the label to its tip
    label_x, tip_x = (0.985, 0.845) if downstream < 0 else (0.925, 0.985)
    axs[0].annotate("Ice flow", xy=(tip_x, 0.91), xytext=(label_x, 0.91), xycoords="axes fraction",
                    ha="right", va="center",
                    arrowprops=dict(arrowstyle="->", color=style.INK, lw=0.8, shrinkA=2.5, shrinkB=0))
    handles += [Line2D([], [], color=style.INK_MUTED, marker="o", label="26 December 2019"),
                Line2D([], [], color=style.INK_MUTED, marker="o", ms=3.2, mfc="white", mew=0.7, ls="none",
                       label="27 December 2019")]
    style.bottom_legend(fig, handles, y=LEGEND_IN / height, frameon=False, center_on=axs)
    style.save(fig, HERE / "radar_layer_slopes.png")


if __name__ == "__main__":
    main()
