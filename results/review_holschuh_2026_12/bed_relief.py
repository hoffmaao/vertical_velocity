r"""Does sliding over bed relief explain the depth structure of the measured vertical strain rate?  The Stokes
slab of stokes_slab.py over the bed of the ApRES line, against the fits of depth_structure.py (Nick Holschuh's
review point 1, 2026-12-17: is there more strain near the bed?).

    cd scripts && python ../results/review_holschuh_2026_12/bed_relief.py

Needs radar_bed_20191226_01.csv (radar_bed.py) and vertical_degree_apres.npz (vertical_degree_test.py) next to
this script.  Reads no radar file.

The slab (thickness 2191 m, sliding at 421 m/yr, uniform viscosity 1e7 Pa yr, free slip; the medians of the
stations of the line) is linear in the bed, so a bed profile along flow gives, by a Fourier transform, the mean
strain rate of the paper's window (eps) and the difference between its lower and upper halves (D) that the
slab would show at every station.  Four beds on the 50 m grid of the radar profile:

  radar bed, leading edge       station surface minus the filtered leading-edge pick of radar_bed.py
  radar bed, strongest return   the same with the strongest return
  station beds                  surface minus thickness at the stations with a fit, shape-preserving cubic between
  BedMachine                    BedMachine Antarctica v4.1 along the line of stations

Station sets (all are stations of the line with a fit, without G2-20-05, whose window is not sampled):
"line" 72; "radar" 54, those where the radar track is within 200 m of the line and at least 1 km inside that
stretch; "well sampled" keeps the stations whose deepest sample covers 90% of the window and whose standard
error of D is below 0.5e-3 /yr.  Distance grows upstream, so a bed profile is reversed before the slab sees it.
p values are those of figS10_bed_link.shifted_spearman (circular shifts along the line).

What the comparison shows (bed_relief.json has the numbers; radar stations, reference viscosity)

  * Long relief drives the mean strain rate as in SSA flow: the mean strain rate predicted from relief longer
    than 13 km alone has Spearman +0.88 to +0.92 with the measured one, and the paper's relation between the
    mean strain rate and the bed slope along flow (-0.89 with BedMachine at these stations) holds with the
    radar and station beds (-0.91 to -0.93; "bed_slope_link").  That is worth knowing because BedMachine's bed
    under this line is not independent of the surface: its source flag there is 5, "IFPA", the ice flow
    perturbation analysis of Ockenden et al. (2023), which inverts surface elevation and velocity for the bed.
  * The short-wavelength response is in the mean strain rate, in the right place: after a running mean along
    the line (Gaussian, sigma 3 km) is removed from both, measured and predicted correlate at +0.49 to +0.70
    at zero lag for the radar and station beds, less beyond +-1 km (at most +0.39).  BedMachine gives +0.40 at
    zero lag and +0.74 with its prediction taken 1.5 km downstream.  The size is not the reference slab's:
    the measured one has 0.41 to 0.52 of the predicted rms (regression slope 0.19 to 0.33).
  * That mismatch sits upstream of 43 km ("stretches": a split made after seeing panel (c), at the place
    where the station spacing changes from 0.5 to 1 km; plain p values).  Downstream of it the ratio is 0.76
    to 0.82 for the radar and station beds, inside what the three-dimensionality of a bed alone does to a
    flowline prediction (0.71 to 0.91; synthetic()).  Upstream, where the radar bed has twice the relief of 1
    to 5 km wavelength (33 to 37 m rms against 17 to 18 m), the slab predicts three to four times the measured
    rms (ratio 0.24 to 0.33; 0.27 to 0.38 with the thickness and speed of each station).  Either the relief
    there is not what the picks say (the stretch holds the disagreement between the radar reflector and the
    ApRES thickness at 63 to 68 km, radar_bed.py) or the ice responds less than the reference slab; not
    resolved.
  * The measured D shows no station-level relation to the predicted D: Spearman -0.04 (leading edge), +0.04
    (strongest return), -0.10 (station beds); nothing at any lag from -3 to +3 km or in any band of
    wavelengths; nothing downstream of 43 km either (-0.01, +0.11, +0.00; 40 stations), where the short-scale
    mean strain rate has about the predicted size.  Yet the slab predicts D of the measured order of magnitude
    (rms 1.7 to 1.9 from the radar bed, 0.84 from the station beds; measured 0.79), and a flowline prediction
    from a perfect bed profile correlates with a three-dimensional truth observed like the stations at +0.67
    to +0.78 (synthetic(); +0.71 to +0.83 without the errors of the measured D).
  * BedMachine's bed gives a weak positive relation (+0.26, p 0.065; +0.37 among the well sampled, at the floor
    of the shift test; +0.55 upstream of 43 km, 14 stations).  It is the smoothest of the four beds (10 m rms
    of relief of 1 to 5 km wavelength against 20 to 25 m), it is itself derived from the surface, its
    prediction is unrelated to those of the other beds (Pearson +0.08 to +0.18), and it is one of many
    combinations tried here: exploratory, not evidence.
  * The slab's own signature is absent: over these beds (+0.39 to +0.69 for the radar and station beds), and
    over synthetic beds observed like the stations (+0.33 to +0.72 in the mean, positive at the 2.5% quantile
    in every case), it makes D grow with the short-scale mean strain rate.  The measured relation is negative
    (-0.27; -0.43 among the well sampled; depth_structure.py, "short_scale").

Bed relief is therefore NOT shown to be the origin of the depth structure.  What bounds the null:

  (i)   The slab's mean strain rate between 2 and 6 thicknesses of wavelength depends on the viscosity: 0.54 to
        1.11 of that of SSA flow for a viscosity three times larger or smaller than the reference (a stiffer
        column rides over the relief).  For the short-scale mean strain rate of the line a column three to
        ten times stiffer lowers the predicted rms by 10 to 15% ("viscosity") and three-dimensionality by 9 to
        29% (synthetic()): together 0.60 to 0.82 of the reference prediction against the measured 0.43, a
        quarter to six tenths of the mismatch on a logarithmic scale.  Errors of the bed profile add relief
        that the ice does not see and so inflate the predicted rms: in synthetic() 19 m rms of bed error
        takes the ratio of the true to the predicted rms from 0.71..0.91 to 0.56..0.84, and the measured 0.43
        or less then occurs in 2.5% of the roughest beds and in none of the others.  None of the three is
        established, and the mismatch is not uniform along the line (above).
  (ii)  The predicted D is carried by relief of 1.3 to 3.3 km wavelength, where 3 m of bed amplitude gives
        |D| = 0.5e-3 /yr, so it needs the bed under the stations to a few metres.  A pick on 6.5 m range
        samples, with off-nadir clutter shared by both picks, may not deliver that, and the predictions of D
        from the radar bed and from the station beds agree only weakly (Pearson +0.39; "between_beds").
        synthetic() puts a number on it: errors of a bed profile of the size by which the bed estimates differ
        (8.6 m rms between the two radar picks, 18.6 m between the radar and the station beds, at wavelengths
        of 1 to 5 km, where the radar bed has 24.7 m of relief) lower the expected Spearman of the predicted
        with the measured D from +0.67..+0.78 to +0.52..+0.59 (2.5% quantile +0.26 to +0.36).  Independent
        errors of that size therefore do not account for a correlation of -0.04.  The test does not cover an
        error shared by all the bed estimates, a radar bed whose short relief is mostly clutter, a rheology
        that is not Newtonian, or basal drag that varies along the line.  The null is "the slab over this
        radar bed does not predict the measured D", not a proof that relief plays no part.
  (iii) Beyond its ends a bed profile is continued by its mirror image.  A continuation that levels off
        instead changes the predictions only within 2 km of the upstream end (3 km for BedMachine) and none
        of the statistics ("end_effects").  Predictions from one band of wavelengths (sharp cut-offs) are
        more sensitive to the choice: a band with p near 0.05 among the dozens of combinations in
        "viscosity" means nothing.

The measured D stays correlated between stations out to about 1 km (semivariance 0.46 of the variance at 0.9
km), while the slab's D is a narrow band near one ice thickness of wavelength: at 0.9 km its semivariance is
1.6 of its variance for the radar beds (anticorrelated) and 1.0 for the station beds and BedMachine.

Figure (the paper's figure style), for a caption: (a) vertical strain rate of the slab over that of SSA flow,
against depth, for bed relief of three wavelengths (the part in phase with the bed slope; the window is
shaded); (b) the two window quantities against wavelength: D over the mean strain rate and the mean strain rate
over that of SSA flow, with their range for a viscosity three times larger or smaller and for a sliding law;
(c) the mean strain rate less its running mean along the line, measured and predicted from the radar bed;
(d) D, measured and predicted.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator

os.environ.setdefault("BEDMACHINE_ANTARCTICA", str(
    Path.home() / ".cache/icepack/NSIDC-0756_BedMachineAntarctica_19700101-20191001_V04.1.nc"))
sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "figures"), str(Path(__file__).resolve().parent)]
import matplotlib                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                         # noqa: E402
from matplotlib.lines import Line2D                     # noqa: E402
from matplotlib.patches import Patch                    # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator      # noqa: E402

import depth_structure as dsx                           # noqa: E402
import figstyle as fs                                   # noqa: E402
import figS10_bed_link as bl                            # noqa: E402
import stokes_slab as ss                                # noqa: E402
import style                                            # noqa: E402

HERE = Path(__file__).resolve().parent
RADAR_BED = HERE / "radar_bed_20191226_01.csv"
K = dsx.K                                               # strain rates in 1e-3 / yr
NEAR_LINE_M = 200.0                                     # the radar bed is compared where the track is this close
MARGIN_KM = 1.0                                         # and this far inside that stretch
REFERENCE = "radar bed, leading edge"
BANDS_H = {"all": None, "short": (ss.SHORTEST, 2.3), "middle": (2.3, 6.0), "long": (6.0, 1e9),
           "middle and long": (2.3, 1e9)}               # wavelengths, in ice thicknesses
VISCOSITIES = (ss.ETA / 3, ss.ETA, 3 * ss.ETA, 10 * ss.ETA)
LAGS_KM = np.arange(-3.0, 3.01, 0.5)
PAIR_KM = ((0.2, 0.7), (0.7, 1.2), (1.2, 2.2), (2.2, 4.5))
UPSTREAM_OF_KM = 62.5                                   # beyond it the radar bed and the ApRES thickness disagree
SPACING_CHANGES_KM = 43.0                               # stations 0.5 km apart downstream of it, 1 km upstream
SYNTH_N, SYNTH_DX_M = 1024, 100.0                       # synthetic beds: cells along and across flow, their size
SYNTH_LONGEST_KM = 60.0                                 # no relief longer than this (the profiles lose their trend)
SYNTH_COLUMNS, SYNTH_SHIFTS = 8, 4                      # every 8th flowline of a bed, 4 positions of the line on each
SYNTH_HURST = (0.5, 0.8)                                # besides the exponent of the spectrum of the radar bed
BAND_KM = (1.0, 5.0)                                    # wavelengths whose rms sets the size of the beds and errors
BED_ERROR_M = (0.0, 3.0, 6.0, 9.0, 13.0, 19.0)          # rms within BAND_KM of the error of a bed profile
PROFILE_RATIOS = (1.0, 2.0, 6.0)                        # wavelengths over the thickness of the profiles of panel (a)
SLIDING_BETA = 162.0                                    # Pa yr / m: 65 kPa at 400 m/yr (stokes_slab.py)
TOP_IN, GAP_IN, BOTTOM_IN, LEGEND_IN = dsx.TOP_IN, dsx.GAP_IN, dsx.BOTTOM_IN, dsx.LEGEND_IN
LETTER_IN = (0.217, 0.156)                              # centre of a panel letter from the left and top of its panel


def beds(on):
    """The grid of the radar profile (km), the track offset on it (m) and the four bed profiles (m)."""
    rb = pd.read_csv(RADAR_BED)
    xg = rb.distance_km.to_numpy()
    ds = xr.open_dataset(dsx.PIPE / "profiles.nc")
    surf = pd.Series(ds["surface_m"].values, index=[str(s) for s in ds["site"].values]).loc[on.site].to_numpy()
    x = on.dist.to_numpy()
    surface = np.interp(xg, x, surf)
    with xr.open_dataset(os.environ["BEDMACHINE_ANTARCTICA"]) as bm:
        px, py = (xr.DataArray(np.interp(xg, x, on[c].to_numpy()), dims="p") for c in ("x", "y"))
        bedmachine = bm["bed"].interp(x=px, y=py).values.astype(float)
    out = {"radar bed, leading edge": surface - rb.leading_edge_filtered_m.to_numpy(),
           "radar bed, strongest return": surface - rb.strongest_filtered_m.to_numpy(),
           "station beds": PchipInterpolator(x, surf - on.H.to_numpy())(np.clip(xg, x[0], x[-1])),
           "BedMachine": bedmachine}
    return xg, rb.track_offset_m.to_numpy(), out


def predict(bed, T, k, band=None, beyond="mirror"):
    """eps and D (1e-3/yr) of the slab along a bed profile on the distance grid (which grows upstream)."""
    return tuple(K * v[::-1] for v in ss.predict(bed[::-1], T, k, band, beyond))


def near_stretch(xg, off):
    """Ends (km) of the longest stretch of the grid where the track is within NEAR_LINE_M of the line."""
    ok = np.r_[False, off < NEAR_LINE_M, False]
    start, stop = np.flatnonzero(ok[1:] & ~ok[:-1]), np.flatnonzero(~ok[1:] & ok[:-1])
    i = int(np.argmax(stop - start))
    return float(xg[start[i]]), float(xg[stop[i] - 1])


def station_sets(on, xg, off):
    """Boolean masks over the stations of ``on`` (see the module docstring)."""
    x = on.dist.to_numpy()
    lo, hi = near_stretch(xg, off)
    radar = (np.interp(x, xg, off) < NEAR_LINE_M) & (x > lo + MARGIN_KM) & (x < hi - MARGIN_KM)
    well = (on.covered & (on.sD < dsx.SIGMA_D_MAX)).to_numpy()
    return {"line": np.ones(len(on), bool), "radar": radar, "radar, well sampled": radar & well,
            f"radar, downstream of {UPSTREAM_OF_KM:g} km": radar & (x < UPSTREAM_OF_KM), "line, well sampled": well}


def compare(a, b):
    """Rank and linear relation of the measured a to the predicted b at stations in their order along the line."""
    rho, p, n = bl.shifted_spearman(a, b)
    return dict(n=int(n), spearman=float(rho), p_shift=float(p), pearson=float(np.corrcoef(a, b)[0, 1]),
                slope_measured_on_predicted=float(np.polyfit(b, a, 1)[0]), rms_measured=float(a.std()),
                rms_predicted=float(b.std()))


def gamma(x, v):
    """dsx.structure without the errors: half the mean squared difference of station pairs over the variance."""
    i, j = np.triu_indices(len(x), 1)
    sep, dv = np.abs(x[i] - x[j]), v[i] - v[j]
    return [float(0.5 * np.mean(dv[(sep >= lo) & (sep < hi)] ** 2) / np.var(v)) for lo, hi in dsx.LAGS_KM]


def pair_rms(x, v):
    """Root mean square difference between station pairs at the separations PAIR_KM."""
    i, j = np.triu_indices(len(x), 1)
    sep, dv = np.abs(x[i] - x[j]), v[i] - v[j]
    return [float(np.sqrt(np.mean(dv[(sep >= lo) & (sep < hi)] ** 2))) for lo, hi in PAIR_KM]


def slab_signature(x, e, D, sigma):
    """The statistic of depth_structure.short_scale for a predicted pair: D against the high-passed eps."""
    hp = dsx.highpass(x, e, sigma)
    return dict(spearman=float(stats.spearmanr(D, hp)[0]), pearson=float(np.corrcoef(D, hp)[0, 1]),
                slope_D_on_strain=float(np.polyfit(hp, D, 1)[0]), same_sign=float(np.mean(np.sign(D) == np.sign(hp))))


def bed_tests(on, m, xg, bed, T, k, H):
    """The slab over one bed against the measurements at the stations m (reference viscosity)."""
    x, eps, D = on.dist.to_numpy()[m], on.eps.to_numpy()[m], on.D.to_numpy()[m]
    well = (on.covered & (on.sD < dsx.SIGMA_D_MAX)).to_numpy()[m]
    at = lambda v, lag=0.0: np.interp(x + lag, xg, v)                       # noqa: E731
    e, Dp = predict(bed, T, k)
    out = dict(n=int(m.sum()), eps=compare(eps, at(e)), D=compare(D, at(Dp)),
               D_well_sampled=compare(D[well], at(Dp)[well]),
               median_abs_D=dict(measured=float(np.median(np.abs(D))), predicted=float(np.median(np.abs(at(Dp))))),
               bands={}, highpass={}, lagged_spearman={})
    for name, band in BANDS_H.items():
        if band is not None:
            eb, Db = predict(bed, T, k, (band[0] * H, band[1] * H))
            out["bands"][name] = dict(wavelength_km=[band[0] * H / 1e3, min(band[1] * H / 1e3, 1e6)],
                                      eps=compare(eps, at(eb)), D=compare(D, at(Db)))
    for sigma in dsx.HIGHPASS_KM:
        hm, hp = dsx.highpass(x, eps, sigma), dsx.highpass(x, at(e), sigma)
        c = compare(hm, hp)
        c["p_plain"] = float(stats.spearmanr(hm, hp)[1])
        c["rms_measured_over_predicted"] = c["rms_measured"] / c["rms_predicted"]
        out["highpass"][f"sigma {sigma:g} km"] = dict(eps=c, slab_signature=slab_signature(x, at(e), at(Dp), sigma))
    hm = dsx.highpass(x, eps, dsx.HIGHPASS_KM[0])
    for lag in LAGS_KM:
        out["lagged_spearman"][f"{lag:+.1f}"] = dict(
            D=float(stats.spearmanr(D, at(Dp, lag))[0]),
            eps_highpassed=float(stats.spearmanr(hm, dsx.highpass(x, at(e, lag), dsx.HIGHPASS_KM[0]))[0]))
    out["pair_rms"] = dict(separations_km=[list(p) for p in PAIR_KM], measured_eps=pair_rms(x, eps),
                           measured_D=pair_rms(x, D), predicted_eps=pair_rms(x, at(e)), predicted_D=pair_rms(x, at(Dp)))
    out["gamma_D"] = dict(lag_km=[float(np.sqrt(lo * hi)) for lo, hi in dsx.LAGS_KM], measured=gamma(x, D),
                          predicted=gamma(x, at(Dp)))
    return out


def viscosity_sweep(on, sets, xg, B, k, H, U):
    """How the comparison changes with the viscosity of the slab, for all wavelengths and for the middle and
    long ones: the predicted D against the measured, the slab's own signature, and the high-passed strain rate."""
    x, eps, D = on.dist.to_numpy(), on.eps.to_numpy(), on.D.to_numpy()
    sigma, out = dsx.HIGHPASS_KM[0], {}
    for eta in VISCOSITIES:
        T = ss.transfer(k, ss.WINDOW, H, U, eta=eta)
        res = {}
        for name, bed in B.items():
            for band_name in ("all", "middle and long"):
                band = BANDS_H[band_name]
                pred = predict(bed, T, k, band and (band[0] * H, band[1] * H))
                for set_name in ("radar", "radar, well sampled") + (() if name.startswith("radar") else ("line",)):
                    m = sets[set_name]
                    e, Dp = (np.interp(x[m], xg, v) for v in pred)
                    c = compare(dsx.highpass(x[m], eps[m], sigma), dsx.highpass(x[m], e, sigma))
                    res[f"{name}; {band_name}; {set_name}"] = dict(
                        D=compare(D[m], Dp), slab_signature=slab_signature(x[m], e, Dp, sigma),
                        eps_highpassed=dict(spearman=c["spearman"], rms_measured=c["rms_measured"],
                                            rms_predicted=c["rms_predicted"]))
        out[f"{eta:.1e} Pa yr"] = res
    return out


def between_beds(on, m, xg, B, T, k):
    """Do the predictions from two estimates of the same bed agree with each other at the stations m?"""
    x = on.dist.to_numpy()[m]
    P = {name: [np.interp(x, xg, v) for v in predict(bed, T, k)] for name, bed in B.items()}
    names, out = list(B), {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ea, eb = (dsx.highpass(x, P[q][0], dsx.HIGHPASS_KM[0]) for q in (a, b))
            out[f"{a} | {b}"] = dict(
                D_pearson=float(np.corrcoef(P[a][1], P[b][1])[0, 1]),
                D_spearman=float(stats.spearmanr(P[a][1], P[b][1])[0]),
                eps_highpassed_pearson=float(np.corrcoef(ea, eb)[0, 1]),
                eps_highpassed_spearman=float(stats.spearmanr(ea, eb)[0]))
    return out


def end_effects(on, m, xg, B, T, k):
    """How much the predictions at the stations m depend on what is assumed beyond the ends of the bed profile:
    the two continuations of stokes_slab.extend against each other, and the two statistics with the second."""
    x, eps, D = on.dist.to_numpy()[m], on.eps.to_numpy()[m], on.D.to_numpy()[m]
    sigma, out = dsx.HIGHPASS_KM[0], {}
    for name, bed in B.items():
        P = {c: [np.interp(x, xg, v) for v in predict(bed, T, k, beyond=c)] for c in ("mirror", "level")}
        d = [np.abs(P["mirror"][j] - P["level"][j]) for j in range(2)]
        far = [float(xg[-1] - x[v > 0.05].min()) if (v > 0.05).any() else 0.0 for v in d]
        out[name] = dict(
            largest_difference=dict(eps=float(d[0].max()), D=float(d[1].max())),
            differ_by_more_than_0p05_within_km_of_the_upstream_end=dict(eps=far[0], D=far[1]),
            level=dict(D_spearman=float(stats.spearmanr(D, P["level"][1])[0]),
                       eps_highpassed_spearman=float(stats.spearmanr(
                           dsx.highpass(x, eps, sigma), dsx.highpass(x, P["level"][0], sigma))[0])))
    return out


def stretches(on, m, xg, B, P, ends):
    """The comparison at the stations m separately downstream and upstream of SPACING_CHANGES_KM, a split made
    after seeing the figure (the predicted swings grow upstream); the stretches are too short for the shift
    test, so the p values are the plain ones.  P[bed] holds the predicted eps and D at all stations; the running
    mean (sigma HIGHPASS_KM[0]) is the one over all of m."""
    x, eps, D = on.dist.to_numpy()[m], on.eps.to_numpy()[m], on.D.to_numpy()[m]
    well = (on.covered & (on.sD < dsx.SIGMA_D_MAX)).to_numpy()[m]
    hm, out = dsx.highpass(x, eps, dsx.HIGHPASS_KM[0]), {}
    parts = (("downstream", x < SPACING_CHANGES_KM, (ends[0], SPACING_CHANGES_KM)),
             ("upstream", x >= SPACING_CHANGES_KM, (SPACING_CHANGES_KM, ends[1])))
    for name, bed in B.items():
        e, Dp = P[name][m].T
        hp = dsx.highpass(x, e, dsx.HIGHPASS_KM[0])
        for part, s, (lo, hi) in parts:
            r, rD, rw = stats.spearmanr(hm[s], hp[s]), stats.spearmanr(D[s], Dp[s]), stats.spearmanr(D[s & well],
                                                                                                     Dp[s & well])
            out[f"{name}; {part}"] = dict(
                n=int(s.sum()), station_spacing_km=float(np.median(np.diff(x[s]))),
                bed_rms_in_band_m=bed_spectrum(xg, bed, lo, hi)["rms_in_band_m"],
                eps_highpassed=dict(spearman=float(r[0]), p_plain=float(r[1]), rms_measured=float(hm[s].std()),
                                    rms_predicted=float(hp[s].std()),
                                    rms_measured_over_predicted=float(hm[s].std() / hp[s].std()),
                                    slope_measured_on_predicted=float(np.polyfit(hp[s], hm[s], 1)[0])),
                D=dict(spearman=float(rD[0]), p_plain=float(rD[1]), rms_measured=float(D[s].std()),
                       rms_predicted=float(Dp[s].std())),
                D_well_sampled=dict(n=int((s & well).sum()), spearman=float(rw[0]), p_plain=float(rw[1])),
                eps_spearman=float(stats.spearmanr(eps[s], e[s])[0]))
    return out


def bed_slope_link(on, sets, xg, B):
    """The paper's relation of the mean strain rate to the bed slope along flow (Fig. 2d: thinning where the bed
    rises along flow) with beds that owe nothing to the surface velocity: the paper takes the slope from
    BedMachine, whose source flag along the whole line is 5, "IFPA" in the file's flag_meanings."""
    x, eps = on.dist.to_numpy(), on.eps.to_numpy()
    df = pd.read_csv(dsx.PIPE / "legendre_fits.csv").set_index("site").loc[on.site].reset_index()
    out = {}
    for set_name in ("line", "radar"):
        m = sets[set_name]
        rho, p, n = bl.shifted_spearman(eps[m], bl.bed_along_line(df)[1][m])
        out[f"paper (BedMachine, its own profiles); {set_name}"] = dict(n=int(n), spearman=float(rho),
                                                                       p_shift=float(p))
        for name, bed in B.items():
            smooth = dsx.gaussian_filter1d(bed, bl.BED_SMOOTH_KM / (xg[1] - xg[0]), mode="nearest")
            rho, p, n = bl.shifted_spearman(eps[m], np.interp(x[m], xg, -np.gradient(smooth, xg)))
            out[f"{name}; {set_name}"] = dict(n=int(n), spearman=float(rho), p_shift=float(p))
    return out


def bed_spectrum(xg, bed, lo, hi):
    """Roughness of a bed profile between lo and hi km: rms about a line, the slope of its power spectrum
    between 1 and 20 km of wavelength, the Hurst exponent of an isotropic surface with such profiles, and the
    rms of the relief in four bands."""
    g = (xg > lo) & (xg < hi)
    b = bed[g] - np.polyval(np.polyfit(xg[g], bed[g], 1), xg[g])
    f = np.fft.rfftfreq(len(b), xg[1] - xg[0])                              # cycles per km
    power = np.abs(np.fft.rfft(b * np.hanning(len(b)))) ** 2
    m = (f > 1 / 20) & (f < 1.0)
    slope = float(np.polyfit(np.log(f[m]), np.log(power[m]), 1)[0])
    lam, bh = np.r_[np.inf, 1 / f[1:]], np.fft.rfft(b)
    bands = {f"{a:g} to {c:g} km": float(np.fft.irfft(np.where((lam >= a) & (lam < c), bh, 0), len(b)).std())
             for a, c in ((1.0, 2.0), (2.0, 5.0), (5.0, 13.0), (13.0, 60.0))}
    return dict(stretch_km=[lo, hi], rms_m=float(b.std()), spectral_slope=slope, hurst=(-slope - 1) / 2,
                rms_by_wavelength_m=bands, rms_in_band_m=_band_rms(b, xg[1] - xg[0], BAND_KM))


def transfer_3d(H, U, eta, n, dx):
    """The slab's eps and D per metre of bed on the wavenumber grid of an n x n bed of spacing dx (axis 0 along
    flow): the flowline solution at |k| with U cos(theta) in place of U, from a table in (cos theta, log |k|)."""
    kap = 2 * np.pi / np.geomspace(ss.SHORTEST * H, 400 * H, 90)[::-1]
    cth = np.linspace(0.02, 1.0, 26)
    table = np.array([[(r["eps"], r["D"]) for r in (ss.window_response(2 * np.pi / q, ss.WINDOW, H, U * c, eta=eta)
                                                   for q in kap)] for c in cth])
    kx = 2 * np.pi * np.fft.fftfreq(n, dx)
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    KK = np.hypot(KX, KY)
    pos = KX > 0
    cos = KX[pos] / KK[pos]
    q = np.column_stack([np.clip(cos, cth[0], 1.0), np.log(KK[pos])])
    ix, iy = np.nonzero(KX < 0)
    fields = []
    for j in range(2):
        look = lambda part: RegularGridInterpolator((cth, np.log(kap)), part(table[:, :, j]),      # noqa: E731
                                                    bounds_error=False, fill_value=0.0)(q)
        f = np.zeros((n, n), complex)
        f[pos] = np.minimum(cos / cth[0], 1.0) * (look(np.real) + 1j * look(np.imag))       # -> 0 across flow
        f[ix, iy] = np.conj(f[(-ix) % n, (-iy) % n])
        fields.append(f)
    return fields[0], fields[1], KK


def _spearman_rows(A, B):
    """Spearman correlation of every row of A with the same row of B."""
    ra, rb = (stats.rankdata(v, axis=1) for v in (A, B))
    ra, rb = ra - ra.mean(axis=1, keepdims=True), rb - rb.mean(axis=1, keepdims=True)
    return (ra * rb).sum(axis=1) / np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))


def _spread(v, at_or_below=None):
    out = dict(mean=float(np.mean(v)), p2_5=float(np.percentile(v, 2.5)), p97_5=float(np.percentile(v, 97.5)))
    if at_or_below is not None:
        out["share_at_or_below_measured"] = float(np.mean(v <= at_or_below))
    return out


def _band_rms(F, dx_km, band):
    """rms of the part of the profiles F (axis 0) with wavelengths within band (km)."""
    f = np.fft.rfftfreq(F.shape[0], dx_km)
    lam = np.r_[np.inf, 1 / f[1:]]
    keep = ((lam >= band[0]) & (lam < band[1])).reshape((-1,) + (1,) * (F.ndim - 1))
    return float(np.fft.irfft(np.where(keep, np.fft.rfft(F, axis=0), 0), F.shape[0], axis=0).std())


def _highpass_rows(x, V, sigma):
    """dsx.highpass for every row of V."""
    W = np.exp(-0.5 * ((x[:, None] - x[None, :]) / sigma) ** 2)
    return V - (V @ W.T) / W.sum(axis=1)


def synthetic_fields(hurst, band_rms, transfers, rng):
    """One isotropic random bed (power-law spectrum, no relief longer than SYNTH_LONGEST_KM, profile rms
    band_rms within BAND_KM) and, in 1e-3/yr on every SYNTH_COLUMNS-th flowline: eps and D of the slab over
    it (the three-dimensional response), eps and D of the flowline prediction from the bed profile, and eps and
    D of the flowline prediction from an error profile of 1 m rms within BAND_KM with equal power per octave
    (as the differences between the bed estimates of the line have)."""
    n, dx = SYNTH_N, SYNTH_DX_M
    (T3e, T3D, KK), (T2e, T2D) = transfers
    cols = np.arange(0, n, SYNTH_COLUMNS)
    amp = np.where(KK > 2 * np.pi / (SYNTH_LONGEST_KM * 1e3), np.maximum(KK, 1e-12) ** (-(hurst + 1.0)), 0.0)
    bh = np.fft.fft2(rng.standard_normal((n, n))) * amp
    bh *= band_rms / _band_rms(np.fft.ifft2(bh).real, dx / 1e3, BAND_KM)
    truth = [K * np.fft.ifft2(T * bh).real[:, cols] for T in (T3e, T3D)]
    rows = np.fft.rfft(np.fft.ifft2(bh).real[:, cols], axis=0)
    flowline = [K * np.fft.irfft(T[:, None] * rows, n, axis=0) for T in (T2e, T2D)]
    f = np.fft.rfftfreq(n, dx)
    pink = np.where(f > 1 / (SYNTH_LONGEST_KM * 1e3), np.maximum(f, 1e-12) ** -0.5, 0.0)
    eh = np.fft.rfft(rng.standard_normal((n, len(cols))), axis=0) * pink[:, None]
    eh /= _band_rms(np.fft.irfft(eh, n, axis=0), dx / 1e3, BAND_KM)
    error = [K * np.fft.irfft(T[:, None] * eh, n, axis=0) for T in (T2e, T2D)]
    return truth, flowline, error


def synthetic(on, sets, H, U, band_rms, hursts, measured, eta=ss.ETA, seed=1):
    """What the tests of this script would give if the slab were the whole truth over a three-dimensional bed.
    The fields of synthetic_fields are sampled like the stations of the line (their spacing; SYNTH_SHIFTS
    positions of the line on each flowline), and the truth for D is scaled to the measured variance less that
    of the standard errors, which are then added as Gaussian noise.  Per Hurst exponent:

      signature   the relation of depth_structure.short_scale, D against the mean strain rate less its running
                  mean over the 72 stations, for all of them and for the well sampled;
      skill       at the radar stations, the Spearman correlation of the truth with the flowline prediction
                  from the bed profile under the stations, against the error of that profile (rms in BAND_KM):
                  for D, and for the high-passed mean strain rate with the ratio of the two rms.

    ``measured`` holds the measured values of the same statistics; every spread comes with the share of the
    synthetic samples at or below the measured value."""
    rng = np.random.default_rng(seed)
    n, dx = SYNTH_N, SYNTH_DX_M
    transfers = (transfer_3d(H, U, eta, n, dx),
                 ss.transfer(2 * np.pi * np.fft.rfftfreq(n, dx), ss.WINDOW, H, U, eta=eta))
    x, D, sD = on.dist.to_numpy(), on.D.to_numpy(), on.sD.to_numpy()
    pos = (x.max() - x) * 1e3 / dx                                          # cells, growing along flow
    signal = np.sqrt(D.var() - np.mean(sD ** 2))
    radar, sigma0 = sets["radar"], dsx.HIGHPASS_KM[0]
    out = {}
    for hurst in hursts:
        fields = synthetic_fields(hurst, band_rms, transfers, rng)
        S = [[] for _ in range(6)]                                          # [samples, stations] of each field
        for shift in rng.uniform(0, n, SYNTH_SHIFTS):
            i0 = np.floor(pos + shift).astype(int)
            w = (pos + shift - i0)[:, None]
            for store, F in zip(S, [f for pair in fields for f in pair]):
                store.append(((1 - w) * F[i0 % n] + w * F[(i0 + 1) % n]).T)
        e3, D3, e2, D2, ee, De = (np.concatenate(v) for v in S)
        noisy = D3 * signal / D3.std(axis=1, keepdims=True) + rng.normal(0.0, sD, D3.shape)
        res = dict(samples=len(D3), signature={}, skill={}, rms=dict(
            D_truth=float(fields[0][1].std()), D_flowline=float(fields[1][1].std()),
            D_per_metre_of_bed_error=float(fields[2][1].std()), eps_truth=float(fields[0][0].std()),
            eps_flowline=float(fields[1][0].std()), median_abs_D_truth=float(np.median(np.abs(fields[0][1])))))
        for sigma in dsx.HIGHPASS_KM:
            hp = _highpass_rows(x, e3, sigma)
            for name in ("line", "line, well sampled"):
                m, ref = sets[name], measured["signature"][f"sigma {sigma:g} km"][name]
                res["signature"][f"sigma {sigma:g} km; {name}"] = dict(
                    measured=ref, without_errors=_spread(_spearman_rows(D3[:, m], hp[:, m]), ref),
                    with_errors_of_D=_spread(_spearman_rows(noisy[:, m], hp[:, m]), ref))
        hp3 = _highpass_rows(x[radar], e3[:, radar], sigma0)
        for err in BED_ERROR_M:
            hp2 = _highpass_rows(x[radar], (e2 + err * ee)[:, radar], sigma0)
            res["skill"][f"{err:g} m"] = dict(
                D=_spread(_spearman_rows(noisy[:, radar], (D2 + err * De)[:, radar]), measured["D"]),
                D_without_errors_of_D=_spread(_spearman_rows(D3[:, radar], (D2 + err * De)[:, radar])),
                eps_highpassed=_spread(_spearman_rows(hp3, hp2), measured["eps_highpassed"]),
                rms_eps_highpassed_truth_over_predicted=_spread(hp3.std(axis=1) / hp2.std(axis=1),
                                                                measured["rms_ratio"]),
                rms_D_predicted=float((D2 + err * De).std()))
        out[f"Hurst {hurst:.2f}"] = res
    return out


def local_slab(on, sets, xg, B, k, speed):
    """The comparison again with a slab of the thickness and the speed of each station instead of the medians
    of the line (the response in D is a narrow band near one thickness of wavelength).  Also returns the
    predicted eps and D at the stations."""
    x, eps, D = on.dist.to_numpy(), on.eps.to_numpy(), on.D.to_numpy()
    P = {name: np.zeros((len(on), 2)) for name in B}
    for i, (H, U) in enumerate(zip(on.H.to_numpy(), speed)):
        T = ss.transfer(k, ss.WINDOW, H, U)
        for name, bed in B.items():
            P[name][i] = [np.interp(x[i], xg, v) for v in predict(bed, T, k)]
    out = dict(thickness_m=[float(on.H.min()), float(on.H.max())], speed_m_yr=[float(speed.min()), float(speed.max())])
    for name in B:
        for set_name in ("radar", "radar, well sampled"):
            m = sets[set_name]
            hm, hp = (dsx.highpass(x[m], v, dsx.HIGHPASS_KM[0]) for v in (eps[m], P[name][m, 0]))
            out[f"{name}; {set_name}"] = dict(eps=compare(eps[m], P[name][m, 0]), D=compare(D[m], P[name][m, 1]),
                                              eps_highpassed=compare(hm, hp))
    return out, P


def line_against_flow(on):
    """Angle (degrees) of the surface velocity of the model (dsx.MODEL, vertical degree 1) from the line of
    stations: the slab is a flowline, and the stations are taken to lie along the flow."""
    z = np.load(dsx.MODEL)
    u = pd.DataFrame(z["u"][0][:, -1, :], index=[str(s) for s in z["station"]]).loc[on.site].to_numpy()
    x, y, d = (on[c].to_numpy() for c in ("x", "y", "dist"))
    tx, ty = -np.gradient(x, d), -np.gradient(y, d)                         # the line, pointing downstream
    dev = np.degrees(np.arctan2(tx * u[:, 1] - ty * u[:, 0], tx * u[:, 0] + ty * u[:, 1]))
    return dict(median=float(np.median(dev)), p5=float(np.percentile(dev, 5)), p95=float(np.percentile(dev, 95)),
                largest=float(np.abs(dev).max()))


def analysis():
    """Everything bed_relief.json holds, and what the figure needs."""
    window, t, covs = dsx.fits()
    on = t[t.online & (t.site != dsx.UNSAMPLED)].reset_index(drop=True)
    xg, off, B = beds(on)
    sets = station_sets(on, xg, off)
    H, U = ss.H_LINE, ss.U_LINE
    k = ss.wavenumbers(len(xg), 1e3 * (xg[1] - xg[0]))
    T = ss.transfer(k, ss.WINDOW, H, U)
    lo, hi = near_stretch(xg, off)
    x, eps, D, sD = (on[c].to_numpy() for c in ("dist", "eps", "D", "sD"))
    speed = pd.read_csv(dsx.PIPE / "legendre_fits.csv").set_index("site").loc[on.site, "speed_m_yr"].to_numpy(float)
    names, inner = list(B), (lo + MARGIN_KM, hi - MARGIN_KM)
    spectra = {name: bed_spectrum(xg, bed, *inner) for name, bed in B.items()}
    tests = {name: bed_tests(on, sets["radar"], xg, bed, T, k, H) for name, bed in B.items()}
    at_stations = {name: np.column_stack([np.interp(x, xg, v) for v in predict(bed, T, k)]) for name, bed in B.items()}
    local, at_stations_local = local_slab(on, sets, xg, B, k, speed)
    hp = tests[REFERENCE]["highpass"][f"sigma {dsx.HIGHPASS_KM[0]:g} km"]["eps"]
    measured = dict(
        signature={f"sigma {s:g} km": {n: float(stats.spearmanr(D[sets[n]], dsx.highpass(x, eps, s)[sets[n]])[0])
                                       for n in ("line", "line, well sampled")} for s in dsx.HIGHPASS_KM},
        D=tests[REFERENCE]["D"]["spearman"], eps_highpassed=hp["spearman"],
        rms_ratio=hp["rms_measured_over_predicted"])
    out = dict(
        slab=dict(thickness_m=H, speed_m_yr=U, viscosity_Pa_yr=ss.ETA, window=list(ss.WINDOW), sliding="free slip"),
        units="strain rates in 1e-3 / yr; p_shift: figS10_bed_link.shifted_spearman; lags in km, positive upstream",
        reference_bed=REFERENCE, near_stretch_km=[lo, hi],
        station_sets={n: dict(n=int(m.sum()), rms_eps=float(eps[m].std()), rms_D=float(D[m].std()),
                              median_abs_D=float(np.median(np.abs(D[m]))),
                              share_of_variance_of_D_from_errors=float(np.mean(sD[m] ** 2) / D[m].var()))
                      for n, m in sets.items()},
        radar_stations=[str(v) for v in on.site[sets["radar"]]],
        beds=tests,
        D_by_station_set={name: {n: compare(D[m], np.interp(x[m], xg, predict(bed, T, k)[1]))
                                 for n, m in sets.items()} for name, bed in B.items()},
        viscosity=viscosity_sweep(on, sets, xg, B, k, H, U),
        between_beds=between_beds(on, sets["radar"], xg, B, T, k),
        bed_spectra=spectra,
        bed_difference_spectra={f"{a} minus {b}": bed_spectrum(xg, B[a] - B[b], *inner)
                                for i, a in enumerate(names) for b in names[i + 1:]},
        bed_slope_link=bed_slope_link(on, sets, xg, B),
        local_slab=local,
        stretches=dict(split_km=SPACING_CHANGES_KM,
                       slab_of_the_line=stretches(on, sets["radar"], xg, B, at_stations, inner),
                       slab_of_each_station=stretches(on, sets["radar"], xg, B, at_stations_local, inner)),
        end_effects=end_effects(on, sets["radar"], xg, B, T, k),
        line_against_flow_degrees=line_against_flow(on),
        measured_for_synthetic=measured,
        synthetic=synthetic(on, sets, H, U, spectra[REFERENCE]["rms_in_band_m"],
                            (spectra[REFERENCE]["hurst"],) + SYNTH_HURST, measured))
    return on, sets, xg, off, B, T, k, out


def report(out):
    """Print the main numbers of bed_relief.json."""
    sp = lambda d: f"{d['mean']:+.2f} [{d['p2_5']:+.2f}, {d['p97_5']:+.2f}]"            # noqa: E731
    s0 = f"sigma {dsx.HIGHPASS_KM[0]:g} km"
    n = out["station_sets"]
    print(f"slab: H {out['slab']['thickness_m']:.0f} m, U {out['slab']['speed_m_yr']:.0f} m/yr, viscosity "
          f"{out['slab']['viscosity_Pa_yr']:.1e} Pa yr; radar track within {NEAR_LINE_M:.0f} m of the line over "
          f"{out['near_stretch_km'][0]:.3f} to {out['near_stretch_km'][1]:.3f} km\nstations: "
          + "; ".join(f"{k} {v['n']}" for k, v in n.items())
          + f"\nmeasured at the radar stations: rms of the mean strain rate {n['radar']['rms_eps']:.2f}, of D "
          f"{n['radar']['rms_D']:.2f} (share of its variance from the errors "
          f"{n['radar']['share_of_variance_of_D_from_errors']:.2f})"
          f"\nflow against the line (degrees): {out['line_against_flow_degrees']}")
    for name, r in out["beds"].items():
        h = r["highpass"][s0]
        print(f"\n{name} (radar stations, {r['n']}):\n"
              f"  mean strain rate: Spearman {r['eps']['spearman']:+.2f} (p {r['eps']['p_shift']:.3f}); long relief "
              f"{r['bands']['long']['eps']['spearman']:+.2f}; high-passed ({s0}) {h['eps']['spearman']:+.2f} "
              f"(p {h['eps']['p_shift']:.3f}), slope {h['eps']['slope_measured_on_predicted']:+.2f}, rms measured "
              f"{h['eps']['rms_measured']:.2f} over predicted {h['eps']['rms_predicted']:.2f} = "
              f"{h['eps']['rms_measured_over_predicted']:.2f}\n"
              f"  D: Spearman {r['D']['spearman']:+.2f} (p {r['D']['p_shift']:.3f}), well sampled "
              f"{r['D_well_sampled']['spearman']:+.2f} (p {r['D_well_sampled']['p_shift']:.3f}); rms predicted "
              f"{r['D']['rms_predicted']:.2f}, measured {r['D']['rms_measured']:.2f}; by band: "
              + "; ".join(f"{b} {v['D']['spearman']:+.2f} (p {v['D']['p_shift']:.3f}, rms "
                          f"{v['D']['rms_predicted']:.2f})" for b, v in r["bands"].items())
              + "\n  the slab's own signature (predicted D against high-passed predicted strain rate): "
              + "; ".join(f"{s} {v['slab_signature']['spearman']:+.2f}" for s, v in r["highpass"].items())
              + "\n  lag (km): " + " ".join(f"{float(lag):+5.1f}" for lag in r["lagged_spearman"])
              + "\n  D:        " + " ".join(f"{v['D']:+5.2f}" for v in r["lagged_spearman"].values())
              + "\n  eps, hp:  " + " ".join(f"{v['eps_highpassed']:+5.2f}" for v in r["lagged_spearman"].values())
              + "\n  gamma of the predicted D: " + " ".join(f"{g:.2f}" for g in r["gamma_D"]["predicted"])
              + "; measured: " + " ".join(f"{g:.2f}" for g in r["gamma_D"]["measured"]))
    print("\npredicted D against measured D by station set (Spearman, p):")
    for name, r in out["D_by_station_set"].items():
        print(f"  {name:28s} " + "; ".join(f"{k} {v['spearman']:+.2f} ({v['p_shift']:.3f})" for k, v in r.items()))
    print("\nviscosity (radar stations): D Spearman (p) | the slab's signature | high-passed strain rate: rms, "
          "Spearman")
    for eta, res in out["viscosity"].items():
        for key, v in res.items():
            if key.endswith("; radar"):
                print(f"  {eta} {key:44s} {v['D']['spearman']:+.2f} ({v['D']['p_shift']:.3f}) | "
                      f"{v['slab_signature']['spearman']:+.2f} | {v['eps_highpassed']['rms_predicted']:.2f} (measured "
                      f"{v['eps_highpassed']['rms_measured']:.2f}), {v['eps_highpassed']['spearman']:+.2f}")
    print("\nagreement of the predictions from two beds at the radar stations (Pearson): D; high-passed strain rate")
    for key, v in out["between_beds"].items():
        print(f"  {key:60s} {v['D_pearson']:+.2f}; {v['eps_highpassed_pearson']:+.2f}")
    print(f"\nrelief with wavelengths of {BAND_KM[0]:g} to {BAND_KM[1]:g} km (m rms): "
          + "; ".join(f"{k} {v['rms_in_band_m']:.1f}" for k, v in out["bed_spectra"].items()) + "\n  differences: "
          + "; ".join(f"{k} {v['rms_in_band_m']:.1f}" for k, v in out["bed_difference_spectra"].items()))
    print("\nmean strain rate against the bed slope along flow (Spearman, p):")
    for key, v in out["bed_slope_link"].items():
        print(f"  {key:52s} n {v['n']} {v['spearman']:+.2f} ({v['p_shift']:.3f})")
    print("\nslab with the thickness and speed of each station: D Spearman (p); high-passed strain rate")
    for key, v in out["local_slab"].items():
        if isinstance(v, dict):
            print(f"  {key:50s} {v['D']['spearman']:+.2f} ({v['D']['p_shift']:.3f}); "
                  f"{v['eps_highpassed']['spearman']:+.2f} ({v['eps_highpassed']['p_shift']:.3f})")
    print(f"\ndownstream and upstream of {out['stretches']['split_km']:g} km (radar stations; plain p): high-passed "
          "strain rate | D")
    for slab, res in out["stretches"].items():
        if isinstance(res, dict):
            for key, v in res.items():
                h, d = v["eps_highpassed"], v["D"]
                print(f"  {slab:20s} {key:40s} n {v['n']}, bed {v['bed_rms_in_band_m']:.1f} m | {h['spearman']:+.2f} "
                      f"(p {h['p_plain']:.2g}), rms {h['rms_measured']:.2f} over {h['rms_predicted']:.2f} = "
                      f"{h['rms_measured_over_predicted']:.2f}, slope {h['slope_measured_on_predicted']:+.2f} | "
                      f"{d['spearman']:+.2f} (p {d['p_plain']:.2g}), rms {d['rms_measured']:.2f}, predicted "
                      f"{d['rms_predicted']:.2f}")
    print("\nmirror against level continuation beyond the ends of the bed profile (radar stations): largest "
          "difference in eps, D; with the level one: Spearman of D, of the high-passed strain rate")
    for key, v in out["end_effects"].items():
        print(f"  {key:28s} {v['largest_difference']['eps']:.2f}, {v['largest_difference']['D']:.2f}; "
              f"{v['level']['D_spearman']:+.2f}, {v['level']['eps_highpassed_spearman']:+.2f}")
    for hurst, r in out["synthetic"].items():
        print(f"\nsynthetic three-dimensional beds, {hurst} ({r['samples']} samples); rms of D: truth "
              f"{r['rms']['D_truth']:.2f}, flowline {r['rms']['D_flowline']:.2f}, per metre of bed error "
              f"{r['rms']['D_per_metre_of_bed_error']:.3f}")
        for key, v in r["signature"].items():
            print(f"  signature, {key:34s} measured {v['measured']:+.2f}; slab {sp(v['with_errors_of_D'])}, at or "
                  f"below the measured {v['with_errors_of_D']['share_at_or_below_measured']:.3f}")
        for key, v in r["skill"].items():
            print(f"  bed error {key:5s} D {sp(v['D'])} (at or below the measured "
                  f"{v['D']['share_at_or_below_measured']:.3f}); high-passed strain rate {sp(v['eps_highpassed'])}, "
                  f"rms truth over predicted {sp(v['rms_eps_highpassed_truth_over_predicted'])}")


def slab_panels(axa, axb, H, U):
    """Panels (a) and (b): what the slab does with bed relief of one wavelength.  Returns the legend handles."""
    zeta = np.linspace(0.0, 1.0, 201)
    axa.axhspan(*ss.WINDOW, color=dsx.SHADE, lw=0, zorder=0)
    for v in (0.0, 1.0):
        axa.axvline(v, color=style.INK_MUTED, lw=0.6, zorder=1)
    handles = []
    for ratio, ls in zip(PROFILE_RATIOS, ("-", "--", ":")):
        ssa = -2j * np.pi / (ratio * H) * U / H                             # SSA flow: -U (db/dx) / H
        axa.plot((ss.strain_profile(ratio * H, zeta, H, U) / ssa).real, zeta, color=style.INK, lw=1.0, ls=ls, zorder=3)
        label = "relief of wavelength $H$ (a)" if ratio == 1 else f"{ratio:g}$H$ (a)"
        handles.append(Line2D([], [], color=style.INK, lw=1.0, ls=ls, label=label))
    axa.set_ylim(1.0, 0.0)
    axa.set_xlim(-0.62, 2.45)
    axa.set_xticks(np.arange(0.0, 2.1, 1.0))
    axa.text(0.97, 0.5 * sum(ss.WINDOW), "window\nof the fits", transform=axa.get_yaxis_transform(), ha="right",
             va="center", fontsize=style.FS_TICK, linespacing=1.1)
    axa.set_xlabel("Strain rate / that of SSA flow")
    axa.set_ylabel(r"$\zeta$ = depth / $H$")

    ratios = np.geomspace(0.4, 60.0, 160)
    marks = [int(np.argmin(np.abs(ratios - r))) for r in ss.RATIOS]
    cases = (dict(), dict(beta=SLIDING_BETA), dict(eta=3 * ss.ETA), dict(eta=ss.ETA / 3))
    R = np.array([[(r["D"] / r["eps"], r["eps"] / (-1j * r["k"] * U / H))
                   for r in (ss.window_response(q * H, ss.WINDOW, H, U, **kw) for q in ratios)] for kw in cases]).real
    for v in (0.0, 1.0):
        axb.axhline(v, color=style.INK_MUTED, lw=0.6, zorder=1)
    for j, label in enumerate(("$D$ / mean strain rate (b)", "mean strain rate / that of SSA flow (b)")):
        colour, marker = style.CATEGORICAL[j], style.MARKERS[j]
        axb.fill_between(ratios, R[:, :, j].min(axis=0), R[:, :, j].max(axis=0), color=colour, alpha=0.22, lw=0,
                         zorder=2)
        axb.plot(ratios, R[0, :, j], color=colour, marker=marker, markevery=marks, zorder=3 + j)
        handles.append(Line2D([], [], color=colour, marker=marker, label=label))
    handles.append(Patch(facecolor=style.INK_MUTED, alpha=0.3, edgecolor="none",
                         label="range: viscosity three times larger or smaller, sliding law (b)"))
    axb.set_xscale("log")
    axb.set_xlim(ratios[0], ratios[-1])
    axb.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20, 50]))
    axb.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axb.xaxis.set_minor_locator(NullLocator())
    lo, hi = R.min(), R.max()
    axb.set_ylim(lo - 0.06 * (hi - lo), hi + 0.30 * (hi - lo))
    axb.set_xlabel("Wavelength of the bed relief / $H$")
    axb.set_ylabel("Ratio")
    return handles


def line_panels(axc, axd, on, m, xg, bed, T, k, tests):
    """Panels (c) and (d): the measurements at the stations m against the slab over one bed.  The running mean
    of (c) is the one of the statistics (over the stations m); between the stations the predicted line has the
    interpolated running mean removed.  Returns the legend handles."""
    x, eps, D, sD, cov = (on[c].to_numpy()[m] for c in ("dist", "eps", "D", "sD", "covered"))
    sigma = dsx.HIGHPASS_KM[0]
    e, Dp = predict(bed, T, k)
    at = lambda v: np.interp(x, xg, v)                                      # noqa: E731
    g = (xg >= x.min() - MARGIN_KM) & (xg <= x.max() + MARGIN_KM)
    running = at(e) - dsx.highpass(x, at(e), sigma)
    colour, marker = style.CATEGORICAL[2], style.MARKERS[2]
    ring = dict(ls="none", marker="o", ms=3.2, mfc="white", mec="0.45", mew=0.7)
    diamond = dict(ls="none", marker="D", ms=3.2, color=style.INK)
    bars = dict(fmt="none", ecolor="0.55", elinewidth=0.5, capsize=0)
    rho = (tests["highpass"][f"sigma {sigma:g} km"]["eps"]["spearman"], tests["D"]["spearman"])
    for ax, meas, err, line, r in ((axc, dsx.highpass(x, eps, sigma), None, e - np.interp(xg, x, running), rho[0]),
                                   (axd, D, sD, Dp, rho[1])):
        style.grid(ax)
        ax.axhline(0.0, color=style.INK_MUTED, lw=0.6, zorder=1)
        ax.plot(xg[g], line[g], color=colour, lw=0.9, zorder=2)
        ax.plot(x, at(line), ls="none", color=colour, marker=marker, ms=2.6, zorder=3)
        if err is not None:
            ax.errorbar(x, meas, yerr=err, zorder=4, **bars)
        ax.plot(x[cov], meas[cov], zorder=5, **diamond)
        ax.plot(x[~cov], meas[~cov], zorder=5, **ring)
        lo = min(line[g].min(), (meas - (0.0 if err is None else err)).min())
        hi = max(line[g].max(), (meas + (0.0 if err is None else err)).max())
        ax.set_ylim(lo - 0.06 * (hi - lo), hi + 0.30 * (hi - lo))
        ax.set_xlim(x.min() - MARGIN_KM, x.max() + MARGIN_KM)
        ax.text(0.985, 1 - LETTER_IN[1] / (ax.get_position().height * ax.figure.get_figheight()),
                rf"$\rho$ = {fs.num(r, '.2f')}", transform=ax.transAxes, ha="right", va="center",
                fontsize=style.FS_TICK)
    unit = f"({style.STRAIN_UNIT})"
    axc.set_ylabel(f"Strain rate less its\nrunning mean {unit}")
    axd.set_ylabel(f"Change with depth, $D$\n{unit}")
    axc.tick_params(labelbottom=False)
    axd.set_xlabel("Distance along the ApRES line (km)")
    return [Line2D([], [], **diamond, label="measured (c, d)"),
            Line2D([], [], **ring, label=f"measured, samples cover < {dsx.COVER_MIN:.0%} of the window"),
            Line2D([], [], color=colour, lw=0.9, marker=marker, ms=2.6, label="slab over the radar bed (c, d)")]


def figure(on, sets, xg, B, T, k, out):
    """The figure of the module docstring."""
    style.use_paper_style()
    rows, gaps = np.array([2.05, 1.45, 1.45]), np.array([GAP_IN, 0.14])     # (c) and (d) share the distance axis
    height = TOP_IN + rows.sum() + gaps.sum() + BOTTOM_IN + LEGEND_IN
    left, right = 0.085, 0.99
    fig = plt.figure(figsize=(style.TWO_COL, height))
    tops = 1 - (TOP_IN + np.r_[0.0, np.cumsum(rows[:-1] + gaps)]) / height
    gs = fig.add_gridspec(1, 2, width_ratios=(1, 2.3), wspace=0.22, left=left, right=right, top=tops[0],
                          bottom=tops[0] - rows[0] / height)
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axc = fig.add_axes([left, tops[1] - rows[1] / height, right - left, rows[1] / height])
    axd = fig.add_axes([left, tops[2] - rows[2] / height, right - left, rows[2] / height], sharex=axc)
    style.grid(axa)
    style.grid(axb)
    handles = slab_panels(axa, axb, out["slab"]["thickness_m"], out["slab"]["speed_m_yr"])
    handles += line_panels(axc, axd, on, sets["radar"], xg, B[REFERENCE], T, k, out["beds"][REFERENCE])
    for ax in (axa, axb, axd):                              # one baseline for the x labels (layer_advection.py)
        ax.xaxis.label.set_verticalalignment("baseline")
        ax.xaxis.labelpad += 0.68 * style.FS_LABEL
    for ax, letter in zip((axa, axb, axc, axd), "abcd"):
        pos = ax.get_position()
        style.panel_letter(ax, letter, x=LETTER_IN[0] / (pos.width * style.TWO_COL),
                           y=1 - LETTER_IN[1] / (pos.height * height))
    style.bottom_legend(fig, handles, ncol=3, y=LEGEND_IN / height, frameon=False, center_on=[axc])
    style.save(fig, HERE / "bed_relief.png")


def main():
    on, sets, xg, off, B, T, k, out = analysis()
    report(out)
    (HERE / "bed_relief.json").write_text(json.dumps(out, indent=1))
    print(f"Saved {HERE / 'bed_relief.json'}")
    figure(on, sets, xg, B, T, k, out)


if __name__ == "__main__":
    main()
