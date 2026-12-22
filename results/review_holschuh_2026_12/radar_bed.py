"""The bed under the ApRES line from the CReSIS radar sounder: the bed echo picked from the 20191226_01
echogram, for the test of bed relief against the depth structure of the strain rate (bed_relief.py; Nick
Holschuh's point 1, email of 2026-12-17).

    cd scripts && python -I ../results/review_holschuh_2026_12/radar_bed.py

Data and gridding are those of radar_layer_slopes.py: the SAR-focused echograms processed by Nick Holschuh
(CSARP_standard_ndh; the files carry no bed pick), traces within 2 km of the line, averaged into 50 m bins
along the line on a 2 m grid of depth below the radar's surface pick (the fast-time sample is 6.5 m of ice).

Picks, in each 50 m bin, within 300 m of the ApRES thickness interpolated between the stations, after the
power is smoothed over 150 m along the line:

  strongest return   the depth of the largest power;
  leading edge       the steepest rise of the power within 60 m above the strongest return.

The two share whatever off-nadir return leads the echo: they are not independent estimates of the bed.  For
the bed profile both are passed through a 450 m running median and a 100 m Gaussian (columns *_filtered_m).

Two things to know before using the profile:

  * the flight joins the ApRES line only 11.6 km along it: the track is 1.5 km from the line at 0 km, 1 km at
    5 km, 0.25 km at 11 km, and within 200 m (43 m at the median) from 11.6 km to the upstream end.  The bed
    under the stations of the first 12 km is not the bed of this profile;
  * between 63 and 68 km the echogram has a flat, bright reflector about 100 m below the ApRES echo-pick
    thickness of G4-30-05, G4-32-05 and G4-36-05, with a step at 63 km.  Which of the two is the bed is not
    resolved here (the JSON lists the stations where a pick is more than 60 m from its median difference to
    the thickness).

The flight runs on beyond both ends of the line.  radar_layer_slopes.section leaves out the traces beyond the
ends; track() still reads them, to mark the bins they fall in (they project onto the end points), and those bins
are dropped here, which keeps the bins of the earlier version.

Writes radar_bed_20191226_01.csv (one row per 50 m bin), radar_bed.json (with the picks at every station of
the line) and radar_bed.{png,pdf}.

Figure (the paper's figure style), for a caption: (a) return power around the bed, relative to the median of
each trace within 300 m of the ApRES thickness, with the two picks and the thickness at the ApRES stations
(diamonds: from the ApRES bed echo; open rings: from BedMachine, where there is no such echo); (b) the picks
minus the thickness, positive (downward) where the radar bed is deeper: symbols at the stations, open where
the thickness is from BedMachine, lines against the thickness interpolated between the stations; (c) distance
of the radar track from the ApRES line, with the 200 m within which the stations are compared with the radar
bed (grey line; beyond it the panels are shaded).
"""
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from pyproj import Transformer
from scipy.ndimage import gaussian_filter1d, median_filter

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "figures"), str(Path(__file__).resolve().parent)]
import matplotlib                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                         # noqa: E402
from matplotlib.colors import Normalize                 # noqa: E402
from matplotlib.lines import Line2D                     # noqa: E402
from matplotlib.patches import Patch                    # noqa: E402

import radar_layer_slopes as rl                         # noqa: E402
import style                                            # noqa: E402

HERE = Path(__file__).resolve().parent
SEGMENT = "20191226_01"
C_AIR = 299792458.0
HALF_WINDOW_M = 300.0                                   # the bed echo is sought this far from the ApRES thickness
SMOOTH_ALONG_M = 150.0                                  # Gaussian sigma of the power along the line before picking
EDGE_ABOVE_M = 60.0                                     # the leading edge is sought this far above the maximum
MEDIAN_M, GAUSS_M = 450.0, 100.0                        # filters of the picks for the bed profile
NEAR_LINE_M = 200.0                                     # the track is "on the line" within this distance
DIFFER_M = 60.0                                         # a pick this far from its median difference is listed
OFFSET_AT_KM = (0.0, 2.0, 5.0, 7.0, 9.0, 11.0, 12.0, 20.0, 40.0, 60.0, 66.0, 67.5)

# figure layout, inches (radar_layer_slopes.py's)
ROWS_IN = (1.65, 1.30, 0.95)
GAP_IN, TOP_IN, BOTTOM_IN, LEGEND_IN = 0.15, 0.14, 0.42, 0.44
SPAN_PAD_KM = 1.0
LETTER_BAND = 0.19                                      # share of panel (a) left white above the echogram
POWER_LIM_DB = (-10.0, 40.0)                            # colour limits, ten bands
SHADE = "0.92"


def track(s, xy, dist):
    """Per 50 m bin of the section: distance of the radar track from the line (m), the surface elevation of
    the radar (aircraft elevation minus the range to its surface pick, m), and whether the bin holds traces
    from beyond an end of the line (they project onto its end point, whatever their distance from it)."""
    T = Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True)
    ss, oo, ee, bb = [], [], [], []
    for fr in rl.SEGMENTS[SEGMENT]:
        with h5py.File(rl.RADAR / SEGMENT / f"Data_{SEGMENT}_{fr}.mat", "r") as f:
            surf, elev = f["Surface"][()].ravel(), f["Elevation"][()].ravel()
            lat, lon = f["Latitude"][()].ravel(), f["Longitude"][()].ravel()
        s_km, o, past = rl.project(*T.transform(lon, lat), xy, dist)
        keep = (o < 2e3) & np.isfinite(surf)            # the traces of rl.section, and those past the ends
        ss.append(s_km[keep] * 1e3)
        oo.append(o[keep])
        ee.append((elev - C_AIR * surf / 2)[keep])
        bb.append(past[keep])
    ss, oo, ee, bb = (np.concatenate(v) for v in (ss, oo, ee, bb))
    idx = np.digitize(ss, np.r_[s - rl.DS / 2, s[-1] + rl.DS / 2]) - 1
    mean = lambda v: np.array([v[(idx == i) & ~bb].mean() if ((idx == i) & ~bb).any() else np.nan   # noqa: E731
                               for i in range(len(s))])
    inside = (idx >= 0) & (idx < len(s))
    return mean(oo), mean(ee), np.bincount(idx[bb & inside], minlength=len(s)) > 0


def picks(z, P, H0):
    """The bed echo in each bin: power within HALF_WINDOW_M of the ApRES thickness (relative depths ``rel``),
    the depth of the strongest return and of its leading edge relative to the ApRES thickness, and the
    strength of the echo above the median of the window (dB)."""
    rel = np.arange(-HALF_WINDOW_M, HALF_WINDOW_M + rl.DZ, rl.DZ)
    W = np.array([np.interp(H0[i] + rel, z, P[i], left=np.nan, right=np.nan) for i in range(len(H0))])
    Ws = gaussian_filter1d(np.where(np.isfinite(W), W, np.nanmin(W)), SMOOTH_ALONG_M / rl.DS, axis=0)
    top = np.argmax(Ws, axis=1)
    grad = np.gradient(gaussian_filter1d(Ws, 2, axis=1), rl.DZ, axis=1)
    edge = np.empty(len(H0))
    for i, j in enumerate(top):
        lo = max(0, j - int(EDGE_ABOVE_M / rl.DZ))
        edge[i] = rel[lo + np.argmax(grad[i, lo:j + 1])] if j > lo else rel[j]
    return rel, W, rel[top], edge, Ws.max(axis=1) - np.median(Ws, axis=1)


def filtered(pick):
    """A pick along the line after a running median and a Gaussian: the bed profile used by bed_relief.py."""
    return gaussian_filter1d(median_filter(pick, int(round(MEDIAN_M / rl.DS)), mode="nearest"),
                             GAUSS_M / rl.DS, mode="nearest")


def stations(s, H0, pmax, pedge, offb):
    """The stations of the line with a thickness, in line order: the picks of the nearest 50 m bin against the
    station's thickness (m, positive where the radar bed is deeper) and the distance of the track there."""
    fits = {r["site"]: r for r in csv.DictReader(open(rl.FITS)) if r["thickness_m"]}
    out = []
    for r in sorted(csv.DictReader(open(rl.PAIRS)), key=lambda r: float(r["distance_km"])):
        if r["site"] not in fits or float(r["offline_km"] or 0) >= rl.ON_LINE_KM:
            continue
        d, H = float(r["distance_km"]), float(fits[r["site"]]["thickness_m"])
        i = int(np.argmin(np.abs(s / 1e3 - d)))
        out.append(dict(site=r["site"], distance_km=d, thickness_m=H,
                        thickness_source=fits[r["site"]]["thickness_source"],
                        strongest_minus_thickness_m=float(H0[i] + pmax[i] - H),
                        leading_edge_minus_thickness_m=float(H0[i] + pedge[i] - H),
                        track_offset_m=float(offb[i])))
    return out


def summary(s, H0, pmax, pedge, snr, offb, st):
    """The numbers of radar_bed.json."""
    km = s / 1e3
    med_mad = lambda v: dict(median=float(np.median(v)),                                 # noqa: E731
                             mad=float(np.median(np.abs(v - np.median(v)))))
    col = lambda key, m: np.array([r[key] for r, keep in zip(st, m) if keep])           # noqa: E731
    echo = np.array([r["thickness_source"] == "echo" for r in st])
    near = echo & (np.array([r["track_offset_m"] for r in st]) < NEAR_LINE_M)
    edge_near, max_near = col("leading_edge_minus_thickness_m", near), col("strongest_minus_thickness_m", near)
    on = offb < NEAR_LINE_M
    runs = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))                         # starts and ends of the runs
    lo, hi = max(zip(runs[::2], runs[1::2]), key=lambda r: r[1] - r[0])
    flat, before = (km >= 63.0) & (km <= 68.0), (km >= 61.0) & (km < 63.0)
    bed = (H0 + pedge)[flat]
    quart = lambda v: dict(median=float(np.median(v)), p25=float(np.percentile(v, 25)),  # noqa: E731
                           p75=float(np.percentile(v, 75)))
    return {
        "segment": SEGMENT, "bins": int(len(s)), "bin_m": rl.DS, "distance_km": [float(km[0]), float(km[-1])],
        "pick": dict(window_about_apres_thickness_m=HALF_WINDOW_M, smoothing_along_line_m=SMOOTH_ALONG_M,
                     leading_edge_sought_above_strongest_m=EDGE_ABOVE_M,
                     profile_filters_m=dict(median=MEDIAN_M, gaussian_sigma=GAUSS_M)),
        "echo_strength_dB_above_window_median": dict(zip(("p05", "p50", "p95"),
                                                         map(float, np.percentile(snr, [5, 50, 95])))),
        "pick_minus_interpolated_apres_thickness_m": {
            "strongest": quart(pmax), "leading_edge": quart(pedge),
            "jumps_over_40_m_between_bins": dict(strongest=int((np.abs(np.diff(pmax)) > 40).sum()),
                                                 leading_edge=int((np.abs(np.diff(pedge)) > 40).sum()))},
        "stations": {
            "on_the_line_with_a_thickness": len(st), "thickness_from_the_apres_bed_echo": int(echo.sum()),
            "echo_stations_strongest_minus_thickness_m": med_mad(col("strongest_minus_thickness_m", echo)),
            "echo_stations_leading_edge_minus_thickness_m": med_mad(col("leading_edge_minus_thickness_m", echo)),
            f"echo_stations_with_track_within_{NEAR_LINE_M:.0f}_m": int(near.sum()),
            "near_track_leading_edge_minus_thickness_m": dict(
                median=float(np.median(edge_near)), rms_about_median=float(np.std(edge_near - np.median(edge_near)))),
            "departing_from_the_median_difference_or_thickness_not_from_echo": [
                r for r in st if r["track_offset_m"] < NEAR_LINE_M and (
                    r["thickness_source"] != "echo"
                    or abs(r["leading_edge_minus_thickness_m"] - np.median(edge_near)) > DIFFER_M
                    or abs(r["strongest_minus_thickness_m"] - np.median(max_near)) > DIFFER_M)],
            "table": st},
        "track_offset_from_line_m": {
            "at_km": {f"{d:g}": float(np.interp(d, km, offb)) for d in OFFSET_AT_KM},
            f"longest_stretch_within_{NEAR_LINE_M:.0f}_m_km": [float(km[lo]), float(km[hi - 1])],
            "median_within_that_stretch": float(np.median(offb[lo:hi])),
            "max_within_that_stretch": float(offb[lo:hi].max()),
            "note": "the flight joins the ApRES line only 11.6 km along it: the bed of this profile is not the bed "
                    "under the stations of the first 12 km (track 0.25 to 1.5 km away)"},
        "disagreement_63_to_68_km": {
            "leading_edge_minus_interpolated_thickness_m": dict(
                mean_63_to_68_km=float(pedge[flat].mean()), mean_61_to_63_km=float(pedge[before].mean())),
            "strongest_minus_interpolated_thickness_m": dict(
                mean_63_to_68_km=float(pmax[flat].mean()), mean_61_to_63_km=float(pmax[before].mean())),
            "rms_of_leading_edge_depth_about_a_line_63_to_68_km_m": float(np.std(
                bed - np.polyval(np.polyfit(km[flat], bed, 1), km[flat]))),
            "stations": [r for r in st if 63.0 <= r["distance_km"] <= 68.0],
            "note": "a flat, bright reflector about 100 m below the ApRES echo-pick thickness of G4-30-05, "
                    "G4-32-05 and G4-36-05, with a step at 63 km; which of the two is the bed is not resolved here"}}


def figure(s, z, P, H0, W, pmax, pedge, offb, st, downstream):
    """The bed echo with the picks and the ApRES thickness, the picks against that thickness, the track."""
    km = s / 1e3
    style.use_paper_style()
    rows = np.array(ROWS_IN)
    height = TOP_IN + rows.sum() + GAP_IN * (len(rows) - 1) + BOTTOM_IN + LEGEND_IN
    fig = plt.figure(figsize=(style.TWO_COL, height))
    gs = fig.add_gridspec(len(rows), 2, width_ratios=[1.0, 0.018], height_ratios=rows, wspace=0.03,
                          hspace=GAP_IN / rows.mean(), left=0.08, right=0.92,
                          top=1 - TOP_IN / height, bottom=(BOTTOM_IN + LEGEND_IN) / height)
    axs = [fig.add_subplot(gs[0, 0])]
    axs += [fig.add_subplot(gs[k, 0], sharex=axs[0]) for k in (1, 2)]
    cax = fig.add_subplot(gs[0, 1])
    series = [("strongest return", pmax, style.CATEGORICAL[0], style.MARKERS[0]),
              ("leading edge", pedge, style.CATEGORICAL[1], style.MARKERS[1])]
    echo = np.array([r["thickness_source"] == "echo" for r in st])
    d_st, H_st = (np.array([r[key] for r in st]) for key in ("distance_km", "thickness_m"))
    diamond = dict(ls="none", marker="D", ms=3.2, color=style.INK)
    ring = dict(ls="none", marker="o", ms=3.2, mfc="white", mec="0.45", mew=0.7)

    # (a) the echogram over the depths of the bed; the white band above it carries the panel letter
    ax = axs[0]
    top, bottom = 100 * np.floor((H0.min() - HALF_WINDOW_M) / 100), 100 * np.ceil((H0.max() + HALF_WINDOW_M) / 100)
    shown = (z >= top) & (z <= bottom)
    cmap, norm = style.discrete("power", Normalize(*POWER_LIM_DB))
    ax.imshow((P - np.nanmedian(W, axis=1)[:, None])[:, shown].T, aspect="auto", cmap=cmap, norm=norm,
              extent=(km[0] - rl.DS / 2e3, km[-1] + rl.DS / 2e3, z[shown][-1] + rl.DZ / 2, z[shown][0] - rl.DZ / 2),
              interpolation="antialiased", interpolation_stage="data", zorder=0)
    style.colorbar(fig, plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax, "Relative power (dB)")
    for _, pick, colour, _ in series:
        ax.plot(km, H0 + pick, color=colour, lw=0.7, zorder=4)
    ax.plot(d_st[echo], H_st[echo], **diamond, mec="white", mew=0.4, zorder=6)
    ax.plot(d_st[~echo], H_st[~echo], **ring, zorder=6)
    ax.set_ylim(bottom, bottom - (bottom - top) / (1 - LETTER_BAND))
    ax.set_yticks(np.arange(top, bottom + 1, 200.0))
    ax.set_ylabel("Depth (m)")

    # (b) the picks against the ApRES thickness, which is known at the stations (the zero line between them)
    ax = axs[1]
    style.grid(ax)
    off_line = np.flatnonzero(offb >= NEAR_LINE_M)
    for a in axs[1:]:
        for run in np.split(off_line, np.flatnonzero(np.diff(off_line) > 1) + 1):
            if len(run) * rl.DS >= 500.0:
                a.axvspan(km[run[0]] - rl.DS / 2e3, km[run[-1]] + rl.DS / 2e3, color=SHADE, lw=0, zorder=0)
    ax.axhline(0.0, color=style.INK_MUTED, lw=0.6, zorder=1)
    for (_, pick, colour, marker), key in zip(series, ("strongest_minus_thickness_m",
                                                      "leading_edge_minus_thickness_m")):
        at = np.array([r[key] for r in st])
        ax.plot(km, pick, color=colour, lw=0.6, zorder=3)
        ax.plot(d_st[echo], at[echo], ls="none", marker=marker, ms=2.6, color=colour, zorder=4)
        ax.plot(d_st[~echo], at[~echo], ls="none", marker=marker, ms=2.6, mfc="white", mec=colour, mew=0.7, zorder=4)
    lo, hi = min(pmax.min(), pedge.min()), max(pmax.max(), pedge.max())
    ax.set_ylim(hi + 0.06 * (hi - lo), lo - 0.36 * (hi - lo))          # deeper downward, as in (a)
    ax.set_yticks(np.arange(100.0 * np.ceil(lo / 100.0), hi + 1.0, 100.0))
    ax.set_ylabel("Radar bed minus\nApRES thickness (m)")

    # (c) the distance of the radar track from the line
    ax = axs[2]
    style.grid(ax)
    ax.axhline(NEAR_LINE_M, color=style.INK_MUTED, lw=0.6, zorder=1)
    ax.plot(km, offb, color=style.INK, lw=0.9, zorder=3)
    ax.set_ylim(-0.04 * offb.max(), 1.5 * offb.max())
    ax.set_yticks(np.arange(0.0, offb.max(), 500.0))
    ax.set_ylabel("Track offset (m)")
    ax.set_xlabel("Distance along the ApRES line (km)")

    for ax in axs[:2]:
        ax.tick_params(labelbottom=False)
    axs[0].set_xlim(km[0] - SPAN_PAD_KM, km[-1] + SPAN_PAD_KM)
    for ax, letter, row in zip(axs, "abc", rows):                      # the letters as far below the top in each
        style.panel_letter(ax, letter, x=0.03, y=1 - 0.09 * rows[0] / row)
    # the way the ice flows, in the band above the echogram: the arrow runs from the label to its tip
    label_x, tip_x = (0.985, 0.845) if downstream < 0 else (0.925, 0.985)
    axs[0].annotate("Ice flow", xy=(tip_x, 0.91), xytext=(label_x, 0.91), xycoords="axes fraction",
                    ha="right", va="center",
                    arrowprops=dict(arrowstyle="->", color=style.INK, lw=0.8, shrinkA=2.5, shrinkB=0))
    handles = [Line2D([], [], color=colour, lw=0.7, marker=marker, ms=2.6, label=name)
               for name, _, colour, marker in series]
    handles += [Line2D([], [], **diamond, label="ApRES thickness, from its bed echo"),
                Line2D([], [], **ring, label="thickness from BedMachine (no ApRES bed echo)"),
                Patch(facecolor=SHADE, edgecolor="none", label=f"track more than {NEAR_LINE_M:.0f} m from the line")]
    style.bottom_legend(fig, handles, ncol=3, y=LEGEND_IN / height, frameon=False, center_on=axs)
    style.save(fig, HERE / "radar_bed.png")


def main():
    xy, dist, downstream, (dH, hH) = rl.line()
    s, z, P, _, _ = rl.section(SEGMENT, rl.SEGMENTS[SEGMENT], xy, dist)
    offb, surface, beyond = track(s, xy, dist)
    s, P, offb, surface = s[~beyond], P[~beyond], offb[~beyond], surface[~beyond]
    H0 = np.interp(s / 1e3, dH, hH)
    rel, W, pmax, pedge, snr = picks(z, P, H0)
    st = stations(s, H0, pmax, pedge, offb)
    out = summary(s, H0, pmax, pedge, snr, offb, st)

    with open(HERE / f"radar_bed_{SEGMENT}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["distance_km", "track_offset_m", "apres_thickness_m", "strongest_depth_m", "leading_edge_depth_m",
                    "strongest_filtered_m", "leading_edge_filtered_m", "echo_strength_dB", "radar_surface_m"])
        for row in zip(s / 1e3, offb, H0, H0 + pmax, H0 + pedge, H0 + filtered(pmax), H0 + filtered(pedge), snr,
                       surface):
            w.writerow([f"{row[0]:.3f}"] + [f"{v:.1f}" for v in row[1:]])
    (HERE / "radar_bed.json").write_text(json.dumps(out, indent=1))

    e = out["echo_strength_dB_above_window_median"]
    p = out["pick_minus_interpolated_apres_thickness_m"]
    q = out["stations"]
    print(f"{SEGMENT}: {len(s)} bins of {rl.DS:.0f} m, {s[0] / 1e3:.2f}-{s[-1] / 1e3:.2f} km ({int(beyond.sum())} "
          f"bins with traces from beyond the ends of the line dropped); bed echo {e['p05']:.1f} / {e['p50']:.1f} / "
          f"{e['p95']:.1f} dB above the median of its window (5 / 50 / 95%)")
    print(f"picks minus the interpolated ApRES thickness: strongest return median {p['strongest']['median']:+.0f} m "
          f"({p['strongest']['p25']:+.0f} to {p['strongest']['p75']:+.0f}), leading edge "
          f"{p['leading_edge']['median']:+.0f} m ({p['leading_edge']['p25']:+.0f} to {p['leading_edge']['p75']:+.0f})")
    a, b, c = (q["echo_stations_strongest_minus_thickness_m"], q["echo_stations_leading_edge_minus_thickness_m"],
               q["near_track_leading_edge_minus_thickness_m"])
    print(f"at the {q['thickness_from_the_apres_bed_echo']} stations with an ApRES bed echo: strongest return "
          f"{a['median']:+.0f} m (mad {a['mad']:.0f}), leading edge {b['median']:+.0f} m (mad {b['mad']:.0f}); with "
          f"the track within {NEAR_LINE_M:.0f} m ({q[f'echo_stations_with_track_within_{NEAR_LINE_M:.0f}_m']}): "
          f"leading edge {c['median']:+.0f} m, rms about the median {c['rms_about_median']:.0f} m")
    t = out["track_offset_from_line_m"]
    print("track offset from the line (m): " + ", ".join(f"{v:.0f} at {k} km" for k, v in t["at_km"].items()))
    lo, hi = t[f"longest_stretch_within_{NEAR_LINE_M:.0f}_m_km"]
    print(f"  within {NEAR_LINE_M:.0f} m from {lo:.1f} to {hi:.1f} km (median {t['median_within_that_stretch']:.0f} m, "
          f"at most {t['max_within_that_stretch']:.0f} m)")
    print(f"stations with the track within {NEAR_LINE_M:.0f} m where a pick is more than {DIFFER_M:.0f} m from its "
          "median difference, or the thickness is not from the ApRES echo (strongest / leading edge minus "
          "thickness; track offset):")
    for r in q["departing_from_the_median_difference_or_thickness_not_from_echo"]:
        print(f"  {r['site']:10s} {r['distance_km']:6.2f} km  H {r['thickness_m']:6.0f} m "
              f"({r['thickness_source']})  {r['strongest_minus_thickness_m']:+5.0f} / "
              f"{r['leading_edge_minus_thickness_m']:+5.0f} m   {r['track_offset_m']:5.0f} m")
    d = out["disagreement_63_to_68_km"]
    print("63-68 km: leading edge minus the interpolated ApRES thickness "
          f"{d['leading_edge_minus_interpolated_thickness_m']['mean_63_to_68_km']:+.0f} m "
          f"({d['leading_edge_minus_interpolated_thickness_m']['mean_61_to_63_km']:+.0f} m over 61-63 km); the "
          f"reflector departs from a line by {d['rms_of_leading_edge_depth_about_a_line_63_to_68_km_m']:.0f} m rms")
    figure(s, z, P, H0, W, pmax, pedge, offb, st, downstream)


if __name__ == "__main__":
    main()
