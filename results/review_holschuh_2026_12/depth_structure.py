r"""Does the vertical strain rate grow toward the bed, and do the polynomial degrees of the fits agree with the
strain-rate profiles expected for ice?  (Nick Holschuh's review point 1, 2026-12-17: Fig. 3b appears to show
larger vertical strain rates near the bed than in the upper ice column, which would be unexpected.)

    cd scripts && python ../results/review_holschuh_2026_12/depth_structure.py

Every one of the 75 fitted stations is fitted again exactly as in the paper (scripts/apres/legendre.py:
orthonormal shifted Legendre polynomials of degree 0-4 on the window 0.060-0.476 H, covariance inflated by the
residual autocorrelation time).  From each fit:

  eps      mean vertical strain rate over the window, [w(b) - w(a)] / (H (b - a));
  D        change of the strain rate with depth: its mean over the lower half of the window minus its mean
           over the upper half.  The strain rate is larger in magnitude at depth where D has the sign of eps;
  c2-c4    the coefficients the paper sums into the "shear" amplitude A_s.

Kinematics (exact for incompressible ice, whatever the rheology): with the horizontal velocity written as
u(x, d) = u_s(x) - delta(x, d), delta the deficit below the surface speed, the strain rate at depth d differs
from the one at the surface by the horizontal divergence of delta.  Along flow, D = d(delta_lower -
delta_upper)/dx_flow: the strain rate changes with depth only where the shear profile changes along flow, and
the sign says which way (D < 0: the deficit shrinks downstream, the deep ice catches up).  A deficit
delta ~ zeta^p puts w - w_linear ~ zeta^(p+1): p = 1 is shear uniform in depth (all the hybrid model can hold
at vertical degree 1), p = 2 the profile of Glen's law where membrane stresses set the viscosity, p = 4 laminar
flow with n = 3.  Their projections on the basis give the ratios c3/c2 and c4/c2 each shape predicts.

The script reports: how often the strain rate grows with depth; which shapes the coefficients admit (the
paper's chi-square test in the space of c2-c4); how c3 and c4 follow c2; the coherence of each quantity along
the line (structure functions over station pairs); the same quantities in the hybrid model with ApRES, solved
at vertical degree 1 to 4 (vertical_degree_test.py); and what the measured D follows along the line
(relations): the bed slope and the basal drag of the SSA inversion and their change along flow, the mean
strain rate and its curvature along the line, the fake D and c2-c4 that the radar layer slopes of
radar_layer_slopes.py would give at each station (a null test: could sloping layers make the
station-to-station pattern?), and the short-scale check (short_scale): the measured D against the mean strain
rate with its running mean along the line removed.  cov(D, eps) = [var(lower half) - var(upper half)] / 2, so
that relation is positive where the short-scale changes of the strain rate grow with depth, as they do over
bed relief shorter than about 2 H in a Stokes slab (stokes_slab.py, bed_relief.py), and negative where they
decay with depth.  The errors of the fits are larger in the lower half of the window and push it toward
positive values (reported with it).  The pipeline's w is positive downward and eps_zz = +dw/d(depth); distance
along the line grows upstream, so d/dx_flow = -d/d(distance).

Station sets (the JSON repeats them under "station_sets"):

  all 75                 the paper's fitted stations: only the counts that must match the paper (growth with
                         depth, shape tests, significance of the coefficients);
  74                     without G2-20-05, whose samples leave the lower half of the window empty but for one:
                         the same counts, the regressions of c3 and c4 on c2, the statistics of the model
                         (plain Spearman p), panels (b) and (c);
  66 covered             the samples reach at least 90% of the window: the counts again, as a check that the
                         extrapolated fits do not make them;
  72 on the line         the 73 fitted stations of the ApRES line (LTG and Lake1 are off it) without G2-20-05:
                         everything that needs a position along the line (coherence, the relations, the
                         layer-slope null test, the short-scale check), panel (a);
  65 on the line, covered        the coherence again, panel (d);
  57 on the line, under the radar   the track of the radar flight is within 200 m (radar_bed.py; the flight
                                 joins the line 11.6 km along it): the layer-slope null test again;
  63 on the line, well sampled   covered and the standard error of D below 0.5e-3/yr: the short-scale check
                                 again (the running mean is always taken over the 72).

Stations whose samples stop short of 90% of the window are flagged, not removed (their fit is extrapolated
over the rest); they are listed under "coverage_flags" in the JSON.

The rank correlations along the line are tested with the paper's shift test (figS10_bed_link.shifted_spearman:
one series is shifted along the line against the other), whose smallest possible p is 1 / (n - 8): 0.016 for
72 stations, 0.018 for 63.

Needs radar_layer_slopes_20191226_01.csv (radar_layer_slopes.py), radar_bed_20191226_01.csv (radar_bed.py)
and vertical_degree_apres.npz (vertical_degree_test.py) next to this script.  Writes
depth_structure.{png,pdf,json} and depth_structure_stations.csv there.

Figure (the paper's figure style), for a caption: (a) change of the vertical strain rate with depth, D, along
the ApRES line: measured (diamonds, bars one standard error; open rings where the samples cover less than 90%
of the window) and in the hybrid model with ApRES solved at vertical degree 1 and 4; the station of the
paper's Fig. 3b is circled in (a) to (c); (b) D against the mean strain rate of the window: the strain rate is
larger in magnitude at depth in the shaded quadrants, and the number of stations is written in each;
(c) the degree-3 against the degree-2 coefficient, with the ratios of the three shear profiles (deficit
~ zeta^p) and the rank correlation; (d) half the mean squared difference between station pairs, over the
variance along the line, against their separation, for the mean strain rate, for D, and for D if its errors
were all that set stations apart.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
from scipy.ndimage import gaussian_filter1d

os.environ.setdefault("BEDMACHINE_ANTARCTICA", str(
    Path.home() / ".cache/icepack/NSIDC-0756_BedMachineAntarctica_19700101-20191001_V04.1.nc"))
sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "figures")]
import matplotlib                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                         # noqa: E402
from matplotlib.lines import Line2D                     # noqa: E402
from matplotlib.patches import Patch                    # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator      # noqa: E402

import figS10_bed_link as bl                            # noqa: E402
import style                                            # noqa: E402
from apres.legendre import design_matrix, fit_profile   # noqa: E402
from fit_legendre import choose_window                  # noqa: E402

HERE = Path(__file__).resolve().parent
PIPE = Path("/media/andrew/wd1/projects/thwaites_ApRES/results/vertical_velocity")
MODEL = HERE / "vertical_degree_apres.npz"
K = style.STRAIN_SCALE                                  # strain rates in 1e-3 / yr
COVER_MIN = 0.9                                         # deepest sample within the window, as a share of it
UNSAMPLED = "G2-20-05"                                  # one sample in the lower half of the window
POWERS = {1: "shear uniform in depth", 2: "Glen's law, membrane stress", 4: "Glen's law, laminar"}
LAGS_KM = ((0.2, 0.7), (0.7, 1.2), (1.2, 2.2), (2.2, 4.5), (4.5, 9.0), (9.0, 18.0), (18.0, 40.0))
NEIGHBOUR_KM = 0.7                                      # stations closer than this are neighbours
HIGHPASS_KM = (3.0, 1.5)                                # sigma of the running means removed along the line
SIGMA_D_MAX = 0.5                                       # "well sampled": covered, standard error of D below this
LAGS_SHIFT_KM = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
SLOPES = HERE / "radar_layer_slopes_20191226_01.csv"    # radar_layer_slopes.py
TRACK = HERE / "radar_bed_20191226_01.csv"              # radar_bed.py: distance of the radar track from the line
TRACK_NEAR_M = 200.0                                    # a station is under the radar where the track is this close
CURVATURE_SMOOTH_KM = 0.5                               # smoothing of the mean strain rate before its curvature
MODEL_DEGREES = (1, 4)                                  # vertical degrees of the model drawn in the figure
TOP_IN, GAP_IN, BOTTOM_IN, LEGEND_IN = 0.06, 0.55, 0.42, 0.44        # figure margins, inches
SHADE = "0.92"                                          # the quadrants where the strain rate grows with depth
FIG3B = "G2-38-05"                                      # the station of the paper's Fig. 3b


def fits():
    """The paper's fit at every station.  Returns the window, one row per station (strain rates in 1e-3/yr,
    coefficients in m/yr, errors inflated by the residual autocorrelation time) and the inflated covariances."""
    ds = xr.open_dataset(PIPE / "profiles.nc")
    lf = pd.read_csv(PIPE / "legendre_fits.csv").set_index("site")
    sites = [str(s) for s in ds["site"].values]
    depth, w_all, sw_all = ds["depth"].values, ds["w"].values, ds["sigma_w"].values
    H = lf.loc[sites, "thickness_m"].to_numpy(float)
    n_seg = np.array([int(np.isfinite(d).sum()) for d in depth])
    zeta_max = np.array([np.nanmax(d) / h if np.isfinite(h) else np.nan for d, h in zip(depth, H)])
    window = choose_window(zeta_max[n_seg >= 100])
    a, b = window
    m = 0.5 * (a + b)
    B = design_matrix(np.array([a, m, b]), 4, window)
    rows, covs = [], []
    for i, s in enumerate(sites):
        r = lf.loc[s]
        if not (r["status"] == "ok" and r["passes_screen"] and r["reaches_window"]):
            continue
        good = np.isfinite(depth[i]) & np.isfinite(w_all[i]) & np.isfinite(sw_all[i])
        f = fit_profile(depth[i][good], w_all[i][good], sigma_w=sw_all[i][good], thickness_m=H[i], degree=4,
                        window=window)
        cov = f.covariance * f.residual_autocorr_time
        # mean strain rate over the window and over its halves, from the fitted w at a, m and b
        whole = (B[2] - B[0]) / (H[i] * (b - a))
        upper, lower = (B[1] - B[0]) / (H[i] * (m - a)), (B[2] - B[1]) / (H[i] * (b - m))
        z = np.sort(depth[i][good] / H[i])
        z = z[(z >= a) & (z <= b)]
        c, sc = f.coefficients, np.sqrt(np.diag(cov))
        rows.append(dict(
            site=s, dist=float(ds["distance_km"].values[i]), H=H[i], n=len(z), n_upper=int((z <= m).sum()),
            n_lower=int((z > m).sum()), cover=(z.max() - a) / (b - a), tau=f.residual_autocorr_time,
            eps=K * whole @ c, s_eps=K * np.sqrt(whole @ cov @ whole), e_up=K * upper @ c, e_lo=K * lower @ c,
            D=K * (lower - upper) @ c, sD=K * np.sqrt((lower - upper) @ cov @ (lower - upper)),
            s_up=K * np.sqrt(upper @ cov @ upper), s_lo=K * np.sqrt(lower @ cov @ lower),
            cov_D_eps=K * K * (lower - upper) @ cov @ whole,
            **{f"c{k}": c[k] for k in range(1, 5)}, **{f"s{k}": sc[k] for k in range(1, 5)},
            resolved=bool(f.shear_significant), share=float(r["shear_share"]),
            x=float(r["x_ps_m"]), y=float(r["y_ps_m"])))
        covs.append(cov)
    t = pd.DataFrame(rows)
    t["online"] = t.site.str.match(r"G\d-")             # the stations of the line; LTG and Lake1 are off it
    t["covered"] = t.cover >= COVER_MIN
    order = np.argsort(t.dist.to_numpy(), kind="stable")
    return window, t.iloc[order].reset_index(drop=True), [covs[k] for k in order]


def shapes(window, powers=(1, 2, 3, 4, 5, 8)):
    """What a deficit delta ~ zeta^p looks like in the window: the ratios c3/c2 and c4/c2 of w ~ zeta^(p+1)
    on the orthonormal basis (Gauss-Legendre quadrature, exact), the share of the surface-to-bed deficit that
    lies above the window's bottom, and the difference between the half-window means of zeta^p (what D
    measures of a unit change of the surface-to-bed deficit)."""
    a, b = window
    m = 0.5 * (a + b)
    x, wt = np.polynomial.legendre.leggauss(24)
    zeta = a + (b - a) * (x + 1) / 2
    Bq = design_matrix(zeta, 5, window)
    out = {}
    for p in powers:
        c = (Bq * (zeta ** (p + 1) * wt / 2)[:, None]).sum(axis=0)
        halves = ((b ** (p + 1) - m ** (p + 1)) / (b - m) - (m ** (p + 1) - a ** (p + 1)) / (m - a)) / (p + 1)
        out[p] = dict(c3_over_c2=float(c[3] / c[2]), c4_over_c2=float(c[4] / c[2]), c5_over_c2=float(c[5] / c[2]),
                      share_above_window_bottom=float(b ** p), half_window_difference=float(halves))
    return out


def growth(t):
    """How often the strain rate is larger in magnitude in the lower half of the window than in the upper."""
    grows = np.sign(t.D) == np.sign(t.eps)
    sig = np.abs(t.D) > 1.96 * t.sD
    n, k = len(t), int(grows.sum())
    neg, neg_sig = int((t.D < 0).sum()), int(((t.D < 0) & sig).sum())
    return dict(
        n=n, larger_at_depth=k, smaller_at_depth=n - k, binomial_p=float(stats.binomtest(k, n).pvalue),
        change_significant=int(sig.sum()), larger_at_depth_among_significant=int((grows & sig).sum()),
        D_negative=neg, D_negative_among_significant=neg_sig,
        D_negative_binomial_p=float(stats.binomtest(neg, n).pvalue),
        D_negative_among_significant_binomial_p=float(stats.binomtest(neg_sig, int(sig.sum())).pvalue),
        median_D=float(t.D.median()), median_abs_D=float(t.D.abs().median()),
        median_abs_eps=float(t.eps.abs().median()), median_abs_D_over_abs_eps=float((t.D.abs() / t.eps.abs()).median()),
        quadrants={"thinning, larger at depth": int(((t.eps < 0) & (t.D < 0)).sum()),
                   "thinning, smaller at depth": int(((t.eps < 0) & (t.D > 0)).sum()),
                   "thickening, larger at depth": int(((t.eps > 0) & (t.D > 0)).sum()),
                   "thickening, smaller at depth": int(((t.eps > 0) & (t.D < 0)).sum())})


def shape_tests(t, covs, shp):
    """The paper's chi-square test in the space of (c2, c3, c4), for a family of shapes: is the fitted
    triplet consistent with c = c2' (1, r3, r4) for some amplitude c2' (2 degrees of freedom)?  "SSA flow" is
    the paper's own test, c2 = c3 = c4 = 0 (3 degrees of freedom); "degree 3" tests c4 = 0 alone."""
    models = {"SSA flow (degree 1)": None, "degree 3": "c4"}
    models.update({f"p = {p}: {POWERS[p]}": np.array([1.0, shp[p]["c3_over_c2"], shp[p]["c4_over_c2"]])
                   for p in POWERS})
    chi = {name: [] for name in models}
    for (_, row), cov in zip(t.iterrows(), covs):
        c, S = row[["c2", "c3", "c4"]].to_numpy(float), np.linalg.inv(cov[2:, 2:])
        for name, r in models.items():
            if r is None:
                chi[name].append(c @ S @ c)
            elif isinstance(r, str):
                chi[name].append(c[2] ** 2 / cov[4, 4])
            else:
                chi[name].append(c @ S @ c - (r @ S @ c) ** 2 / (r @ S @ r))
    chi = pd.DataFrame(chi, index=t.index)
    dof = {name: 3 if r is None else 1 if isinstance(r, str) else 2 for name, r in models.items()}
    rejected = pd.DataFrame({name: stats.chi2.sf(chi[name], dof[name]) < 0.05 for name in models})
    powers = [name for name in models if name.startswith("p = ")]
    best = chi[powers].to_numpy().argmin(axis=1)
    use = (t.site != UNSAMPLED).to_numpy()
    out = {name: dict(dof=dof[name], rejected=int(rejected[name].sum()), of=len(t),
                      rejected_among_covered=int((rejected[name] & t.covered).sum()), covered=int(t.covered.sum()),
                      median_chi2=float(chi[name].median())) for name in models}
    out["best single power"] = {name: int((best[use] == k).sum()) for k, name in enumerate(powers)}
    out["best single power, among resolved"] = {name: int(((best == k) & use & t.resolved).sum())
                                                for k, name in enumerate(powers)}
    return out, rejected


def coefficients(t, shp, n_boot=4000):
    """Which degrees carry the signal, and how the degree-3 and degree-4 coefficients follow the degree-2 one."""
    sig = {k: (t[f"c{k}"].abs() > 1.96 * t[f"s{k}"]) for k in (2, 3, 4)}
    res = t.resolved
    out = {"individually_significant": {f"c{k}": int(sig[k].sum()) for k in sig},
           "median_abs_z": {f"c{k}": float((t[f"c{k}"].abs() / t[f"s{k}"]).median()) for k in sig},
           "resolved": int(res.sum()),
           "resolved_without_significant_c2": int((res & ~sig[2]).sum()),
           "resolved_with_only_c2_significant": int((res & sig[2] & ~sig[3] & ~sig[4]).sum()),
           "resolved_with_no_coefficient_significant": int((res & ~sig[2] & ~sig[3] & ~sig[4]).sum())}
    u = t[t.site != UNSAMPLED]
    rng = np.random.default_rng(20261219)
    for k in (3, 4):
        x, y, wt = u.c2.to_numpy(), u[f"c{k}"].to_numpy(), 1 / u[f"s{k}"].to_numpy() ** 2
        slope = lambda i: float((wt[i] * x[i] * y[i]).sum() / (wt[i] * x[i] ** 2).sum())     # noqa: E731
        boot = [slope(rng.integers(0, len(u), len(u))) for _ in range(n_boot)]
        rho, p = stats.spearmanr(x, y)
        strong = (u.c2.abs() > 3 * u.s2).to_numpy()
        ratio = y[strong] / x[strong]
        out[f"c{k}_on_c2"] = dict(
            slope=slope(np.arange(len(u))), slope_ci95=[float(v) for v in np.percentile(boot, [2.5, 97.5])],
            spearman=float(rho), p=float(p), same_sign=float(np.mean(np.sign(x) == np.sign(y))),
            n=len(u), n_c2_above_3_sigma=int(strong.sum()), median_ratio=float(np.median(ratio)),
            ratio_iqr=[float(v) for v in np.percentile(ratio, [25, 75])],
            expected={f"p = {p_}": shp[p_][f"c{k}_over_c2"] for p_ in POWERS})
    return out


def structure(x, v, sv):
    """Half the mean squared difference between station pairs, by separation, over the variance along the line
    (0: neighbours agree; 1: no more alike than any two stations), and the same from the formal errors alone."""
    i, j = np.triu_indices(len(x), 1)
    sep, dv, se = np.abs(x[i] - x[j]), v[i] - v[j], np.hypot(sv[i], sv[j])
    rows = []
    for lo, hi in LAGS_KM:
        m = (sep >= lo) & (sep < hi)
        rows.append(dict(lag_km=float(np.sqrt(lo * hi)), pairs=int(m.sum()),
                         gamma=float(0.5 * np.mean(dv[m] ** 2) / np.var(v)),
                         gamma_median=float(np.median(dv[m] ** 2) / 0.455 / 2 / np.var(v)),
                         gamma_errors=float(0.5 * np.mean(se[m] ** 2) / np.var(v)),
                         median_abs_chi=float(np.median(np.abs(dv[m] / se[m])))))
    return rows


def coherence(on):
    """Along-line coherence of the depth-mean strain rate, of D and of the coefficients, and the agreement of
    neighbouring stations.  ``on``: the stations of the line, in order, without the unsampled one."""
    x = on.dist.to_numpy()
    series = {"eps": (on.eps, on.s_eps), "D": (on.D, on.sD), "c2": (on.c2, on.s2), "c3": (on.c3, on.s3),
              "c4": (on.c4, on.s4)}
    near = np.diff(x) < NEIGHBOUR_KM
    out = {}
    for name, (v, sv) in series.items():
        v, sv = v.to_numpy(), sv.to_numpy()
        rho, p = stats.spearmanr(v[:-1][near], v[1:][near])
        chi = (v[1:] - v[:-1])[near] / np.hypot(sv[1:], sv[:-1])[near]
        out[name] = dict(rms=float(np.std(v)), median_sigma=float(np.median(sv)), structure=structure(x, v, sv),
                         neighbours=dict(pairs=int(near.sum()), spearman=float(rho), p=float(p),
                                         same_sign=float(np.mean(np.sign(v[:-1][near]) == np.sign(v[1:][near]))),
                                         beyond_3_sigma=int((np.abs(chi) > 3).sum())))
    return out


def model_structure(t, window):
    """The same quantities in the hybrid model with ApRES at its MAP state, solved at vertical degree 1 to 4
    (vertical_degree_test.py): D, the coefficients of its vertical velocity, and where its shear sits."""
    z = np.load(MODEL)
    names = [str(s) for s in z["station"]]
    idx = np.array([names.index(s) for s in t.site])
    a, b = window
    m = 0.5 * (a + b)
    depth = 1.0 - z["zeta"][::-1]                         # model zeta: 0 at the bed, 1 at the surface
    xq, wq = np.polynomial.legendre.leggauss(24)
    zq = a + (b - a) * (xq + 1) / 2
    Bq = design_matrix(zq, 4, window) * (wq / 2)[:, None]
    fine_up, fine_lo = np.linspace(a, m, 201), np.linspace(m, b, 201)
    use = (t.site != UNSAMPLED).to_numpy()
    out, cols = {}, {}
    for j, k in enumerate(z["vdegree"]):
        eps = z["eps"][j][idx][:, ::-1]                   # (station, depth), 1/yr
        u = z["u"][j][idx][:, ::-1]                       # surface first
        D = K * np.array([np.interp(fine_lo, depth, e).mean() - np.interp(fine_up, depth, e).mean() for e in eps])
        mean = K * np.array([np.interp(np.linspace(a, b, 401), depth, e).mean() for e in eps])
        # coefficients of the model's vertical velocity, w(d) = H int eps dd, on the paper's basis
        w = np.concatenate([np.zeros((len(eps), 1)),
                            np.cumsum(0.5 * (eps[:, 1:] + eps[:, :-1]) * np.diff(depth), axis=1)], axis=1)
        c = np.array([Bq.T @ np.interp(zq, depth, wi) for wi in w]) * t.H.to_numpy()[:, None]
        flow = u[:, 0] / np.hypot(*u[:, 0].T)[:, None]
        deficit = ((u[:, :1] - u) * flow[:, None, :]).sum(-1)             # along the surface flow, m/yr
        at_b = np.array([np.interp(b, depth, d) for d in deficit])
        rho, p = stats.spearmanr(D[use], t.D[use])
        cols[int(k)] = dict(D=D, eps=mean, c2=c[:, 2], c3=c[:, 3], c4=c[:, 4])
        out[f"vertical degree {int(k)}"] = dict(
            median_D=float(np.median(D[use])), median_abs_D=float(np.median(np.abs(D[use]))),
            spearman_with_measured_D=float(rho), p=float(p),
            same_sign_as_measured=float(np.mean(np.sign(D[use]) == np.sign(t.D[use]))),
            larger_at_depth=int((np.sign(D[use]) == np.sign(mean[use])).sum()), n=int(use.sum()),
            spearman_mean_strain=float(stats.spearmanr(mean[use], t.eps[use])[0]),
            median_shear_amplitude=float(np.median(np.sqrt((c[use, 2:] ** 2).sum(1)))),
            c3_over_c2=float((c[use, 2] * c[use, 3]).sum() / (c[use, 2] ** 2).sum()),
            c4_over_c2=float((c[use, 2] * c[use, 4]).sum() / (c[use, 2] ** 2).sum()),
            median_surface_minus_bed=float(np.median(deficit[use, -1])),
            median_share_of_deficit_above_window_bottom=float(np.median(at_b[use] / deficit[use, -1])),
            median_surface_speed=float(np.median(np.hypot(*u[use, 0].T))))
    out["measured"] = dict(median_shear_amplitude=float(np.median(np.sqrt(
        (t.loc[use, ["c2", "c3", "c4"]].to_numpy() ** 2).sum(1)))), median_abs_D=float(t.D[use].abs().median()))
    return out, cols


def highpass(x, v, sigma):
    """v minus its Gaussian-weighted running mean over the stations at x (sigma in km)."""
    W = np.exp(-0.5 * ((x[:, None] - x[None, :]) / sigma) ** 2)
    return v - (W @ v) / W.sum(axis=1)


def fit_errors(q):
    """What the errors of the fits alone would do to the relation of D to the mean strain rate: the standard
    errors of the strain rates of the two halves of the window, and the error covariance of D with the mean
    strain rate (positive where the lower half carries the larger error)."""
    return dict(median_error_upper_half=float(q.s_up.median()), median_error_lower_half=float(q.s_lo.median()),
                n_lower_half_error_larger=int((q.s_lo > q.s_up).sum()),
                n_error_covariance_D_strain_positive=int((q.cov_D_eps > 0).sum()),
                mean_error_covariance_D_strain=float(q.cov_D_eps.mean()))


def short_scale(on):
    """Do the short-scale changes of the strain rate along the line grow or decay with depth?  The mean strain
    rate of the window, less its running mean along the line (HIGHPASS_KM), against D and against the strain
    rates of the two halves of the window.  A response to bed relief shorter than twice the ice thickness
    grows toward the bed (stokes_slab.py: D / eps of +0.13 to +1.65), which would make the relation of D to
    the high-passed strain rate positive and the anomalies of the lower half the larger ones.  The running
    means are taken over all the stations of ``on``; "well sampled" keeps the covered stations with a standard
    error of D below SIGMA_D_MAX.  p values: figS10_bed_link.shifted_spearman (circular shifts along the line),
    whose floor is 1 / (1 + number of shifts).  ``fit_errors`` says which way the errors of the fits push the
    relation: they are larger in the lower half of the window, so their covariance of D with the mean strain
    rate is positive."""
    x, D = on.dist.to_numpy(), on.D.to_numpy()
    sets = {"all": np.ones(len(on), bool), "well sampled": (on.covered & (on.sD < SIGMA_D_MAX)).to_numpy()}
    out = {}
    for sigma in HIGHPASS_KM:
        hp, up, lo = (highpass(x, on[c].to_numpy(), sigma) for c in ("eps", "e_up", "e_lo"))
        res = {}
        for name, m in sets.items():
            rho, p, n = bl.shifted_spearman(D[m], hp[m])
            res[name] = dict(
                n=int(n), spearman=float(rho), p_shift=float(p), p_floor=float(1 / (1 + n - 2 * bl.MIN_SHIFT + 1)),
                pearson=float(np.corrcoef(D[m], hp[m])[0, 1]), slope_D_on_strain=float(np.polyfit(hp[m], D[m], 1)[0]),
                same_sign=float(np.mean(np.sign(D[m]) == np.sign(hp[m]))),
                rms_strain=float(hp[m].std()), rms_upper_half=float(up[m].std()), rms_lower_half=float(lo[m].std()),
                correlation_of_halves=float(np.corrcoef(up[m], lo[m])[0, 1]),
                slope_lower_on_upper=float(np.polyfit(up[m], lo[m], 1)[0]),
                slope_upper_on_lower=float(np.polyfit(lo[m], up[m], 1)[0]),
                covariance_D_strain=float(np.cov(D[m], hp[m])[0, 1]), fit_errors=fit_errors(on[m]))
        lags = {}
        for lag in LAGS_SHIFT_KM:
            ok = (x + lag >= x.min()) & (x + lag <= x.max())
            lags[f"{lag:+.1f}"] = float(stats.spearmanr(D[ok], np.interp(x + lag, x, hp)[ok])[0])
        out[f"sigma {sigma:g} km"] = dict(sets=res, lagged_spearman=lags)
    return out


def _rank(a, b):
    rho, p, n = bl.shifted_spearman(np.asarray(a, float), np.asarray(b, float))
    return dict(spearman=float(rho), p_shift=float(p), n=int(n))


def layer_slope_null(on, window):
    """Could sloping layers make the station-to-station pattern?  Their advection past the radar adds to the
    measured vertical velocity a fake term -delta(zeta) sin(alpha(zeta)) (layer_advection.py), delta the speed
    deficit below the surface and alpha the layer slope along flow.  With delta ~ zeta^p and the slopes read
    from the radargram (radar_layer_slopes.py; smoothed over 1 km, and unsmoothed), the fake term is projected
    on the paper's basis and its D and coefficients are compared with the measured ones by rank over the
    stations.  The amplitude of delta is taken equal at all stations: it scales the fake term, not its order."""
    a, b = window
    m = 0.5 * (a + b)
    xq, wq = np.polynomial.legendre.leggauss(24)
    zq = a + (b - a) * (xq + 1) / 2
    Bq = design_matrix(zq, 4, window) * (wq / 2)[:, None]
    B = design_matrix(np.array([a, m, b]), 4, window)
    halves = (B[2] - B[1]) / (b - m) - (B[1] - B[0]) / (m - a)
    tab = pd.read_csv(SLOPES)
    out = {}
    for col, label in (("slope_smooth_deg", "slopes smoothed over 1 km"), ("slope_deg", "slopes unsmoothed")):
        g = tab.pivot_table(index="distance_km", columns="zeta", values=col, dropna=False)
        dk, lv, grid = g.index.to_numpy(float), g.columns.to_numpy(float), g.to_numpy(float)
        ok = np.isfinite(grid)
        prof = np.array([[np.interp(d, dk[ok[:, j]], grid[ok[:, j], j]) for j in range(len(lv))] for d in on.dist])
        alpha = np.radians(np.array([np.interp(zq, lv, pr) for pr in prof]))      # (station, depth)
        out[label] = {}
        for p in POWERS:
            c = (-(zq ** p) * np.sin(alpha)) @ Bq                                  # per unit of deficit
            fake = dict(D=(c @ halves) / on.H.to_numpy(), c2=c[:, 2], c3=c[:, 3], c4=c[:, 4])
            out[label][f"p = {p}"] = {q: _rank(on[q], v) for q, v in fake.items()}
    return out


def under_the_radar(on):
    """The stations of the line that the radar flight passes over: its track (radar_bed.py) is within
    TRACK_NEAR_M of them.  The flight joins the line only 11.6 km along it; over the first stations the layer
    slopes of radar_layer_slopes.py are those of ice 0.2 to 1.5 km to the side."""
    track = pd.read_csv(TRACK)
    return np.interp(on.dist.to_numpy(), track.distance_km, track.track_offset_m) <= TRACK_NEAR_M


def relations(on, window):
    """What the measured D follows along the line.  ``on``: the stations of the line, in order, without the
    unsampled one; p values from circular shifts along the line (figS10_bed_link.shifted_spearman).  The bed
    slope along flow and the basal drag of the SSA inversion are the paper's (figS10_bed_link.py: BedMachine
    smoothed over 2 km); the integral of D against distance is, by the kinematics above, the change along the
    line of (deficit of the lower half - deficit of the upper half)."""
    df = pd.read_csv(PIPE / "legendre_fits.csv").set_index("site").loc[on.site].reset_index()
    bed, slope = bl.bed_along_line(df)
    tau_b = bl.ssa_basal_shear_stress(df)
    x, D, eps = on.dist.to_numpy(), on.D.to_numpy(), on.eps.to_numpy()
    along = lambda v: -np.gradient(v, x)                 # noqa: E731  per km of flow (toward smaller distance)
    xg = np.arange(x.min(), x.max() + 1e-9, 0.25)
    es = gaussian_filter1d(np.interp(xg, x, eps), CURVATURE_SMOOTH_KM / 0.25, mode="nearest")
    curvature = np.interp(x, xg, np.gradient(np.gradient(es, xg), xg))
    pairs = {"D vs bed slope along flow": (D, slope), "D vs SSA basal drag": (D, tau_b),
             "D vs along-flow change of the SSA basal drag": (D, along(tau_b)),
             "D vs along-flow change of the bed slope": (D, along(slope)), "D vs mean strain rate": (D, eps),
             "D vs minus the curvature of the mean strain rate along the line": (D, -curvature),
             "|D| vs |bed slope along flow|": (np.abs(D), np.abs(slope)), "|D| vs SSA basal drag": (np.abs(D), tau_b),
             "|D| vs |mean strain rate|": (np.abs(D), np.abs(eps))}
    cum = -np.concatenate([[0.0], np.cumsum(0.5 * (D[1:] + D[:-1]) * np.diff(x))])       # 1e-3/yr x km = m/yr
    under = on[under_the_radar(on)].reset_index(drop=True)
    out = {"n": len(on), "n_under_the_radar": len(under),
           "bed and drag": {name: _rank(u, v) for name, (u, v) in pairs.items()},
           "integral of D along the line": dict(range_m_yr=float(np.ptp(cum)), min_at_km=float(x[cum.argmin()]),
                                                max_at_km=float(x[cum.argmax()])),
           "radar layer slopes": {"line": layer_slope_null(on, window),
                                  "line, under the radar": layer_slope_null(under, window)},
           "short scale": short_scale(on)}
    return out, dict(bed=bed, bed_slope=slope, tau_b=tau_b, integral=cum)


def report(out):
    """The headline numbers of depth_structure.json, printed."""
    for name, r in out["growth_with_depth"].items():
        print(f"growth, {name} ({r['n']}): larger at depth {r['larger_at_depth']}, smaller {r['smaller_at_depth']} "
              f"(binomial p {r['binomial_p']:.2f}); change significant at {r['change_significant']}, of which "
              f"larger {r['larger_at_depth_among_significant']}; D < 0 at {r['D_negative']} (p "
              f"{r['D_negative_binomial_p']:.3f}) and at {r['D_negative_among_significant']} of the significant (p "
              f"{r['D_negative_among_significant_binomial_p']:.3f}); median D "
              f"{r['median_D']:+.3f}, |D| {r['median_abs_D']:.3f}, |eps| {r['median_abs_eps']:.2f}; quadrants "
              + "/".join(str(v) for v in r["quadrants"].values()))
    f = out["fig3b_station"]
    print(f"{f['site']}: eps {f['eps']:+.3f} +- {f['s_eps']:.3f}; upper half {f['e_up']:+.3f}, lower half "
          f"{f['e_lo']:+.3f}; D {f['D']:+.3f} +- {f['sD']:.3f} ({abs(f['D_over_sigma']):.1f} sigma)")
    for name, r in out["shape_tests"].items():
        print(f"shape, {name}: " + (f"rejected at {r['rejected']} of {r['of']} ({r['rejected_among_covered']} of "
                                     f"{r['covered']} covered), median chi2 {r['median_chi2']:.1f}"
                                     if "rejected" in r else str(r)))
    c = out["coefficients"]
    print(f"individually significant: {c['individually_significant']}; of the {c['resolved']} resolved: "
          f"{c['resolved_without_significant_c2']} without a significant c2, "
          f"{c['resolved_with_only_c2_significant']} with only c2, "
          f"{c['resolved_with_no_coefficient_significant']} with none")
    for k in (3, 4):
        r = c[f"c{k}_on_c2"]
        print(f"c{k} on c2: slope {r['slope']:+.3f} [{r['slope_ci95'][0]:+.3f}, {r['slope_ci95'][1]:+.3f}], "
              f"Spearman {r['spearman']:+.2f} (p {r['p']:.2g}, n {r['n']})")
    for name, co in out["coherence"].items():
        for q in ("eps", "D"):
            print(f"gamma of {q}, {name}: " + " ".join(f"{g['gamma']:.2f}" for g in co[q]["structure"])
                  + f"; neighbours {co[q]['neighbours']['spearman']:+.2f} (p {co[q]['neighbours']['p']:.2g})")
    for name, r in out["model"].items():
        if name != "measured":
            print(f"model, {name}: median |D| {r['median_abs_D']:.3f}; Spearman with the measured D "
                  f"{r['spearman_with_measured_D']:+.2f} (p {r['p']:.2f}), with the mean strain rate "
                  f"{r['spearman_mean_strain']:+.2f}")
    rel = out["relations"]
    for name, r in rel["bed and drag"].items():
        print(f"{name}: {r['spearman']:+.2f} (p {r['p_shift']:.3f}, n {r['n']})")
    print("integral of D along the line:", rel["integral of D along the line"])
    for name, null in rel["radar layer slopes"].items():
        for label, d in null.items():
            for power, q in d.items():
                print(f"layer-slope null, {name}, {label}, {power}: "
                      + "  ".join(f"{a} {b['spearman']:+.2f} (p {b['p_shift']:.2f})" for a, b in q.items()))
    for sigma, d in rel["short scale"].items():
        for name, r in d["sets"].items():
            print(f"short scale, {sigma}, {name} ({r['n']}): D against the high-passed strain rate "
                  f"{r['spearman']:+.2f} (p {r['p_shift']:.3f}, floor {r['p_floor']:.3f}), slope "
                  f"{r['slope_D_on_strain']:+.3f}; rms upper half {r['rms_upper_half']:.2f}, lower half "
                  f"{r['rms_lower_half']:.2f}; lower on upper {r['slope_lower_on_upper']:.2f}, upper on lower "
                  f"{r['slope_upper_on_lower']:.2f}")
            e = r["fit_errors"]
            print(f"    covariance of D with the high-passed strain rate {r['covariance_D_strain']:+.3f}; from the "
                  f"errors of the fits alone {e['mean_error_covariance_D_strain']:+.3f} (positive at "
                  f"{e['n_error_covariance_D_strain_positive']} of {r['n']}; median error of the upper half "
                  f"{e['median_error_upper_half']:.3f}, of the lower half {e['median_error_lower_half']:.3f})")


def figure(t, on, cols, coh, shp, out):
    """The figure of the module docstring."""
    style.use_paper_style()
    rows = np.array([1.70, 1.95])
    height = TOP_IN + rows.sum() + GAP_IN + BOTTOM_IN + LEGEND_IN
    fig = plt.figure(figsize=(style.TWO_COL, height))
    gs = fig.add_gridspec(2, 3, height_ratios=rows, hspace=GAP_IN / rows.mean(), wspace=0.40, left=0.085,
                          right=0.99, top=1 - TOP_IN / height, bottom=(BOTTOM_IN + LEGEND_IN) / height)
    axa = fig.add_subplot(gs[0, :])
    axb, axc, axd = (fig.add_subplot(gs[1, k]) for k in range(3))
    for ax in (axa, axb, axc, axd):
        style.grid(ax)
    ring = dict(ls="none", marker="o", ms=3.2, mfc="white", mec="0.45", mew=0.7)
    diamond = dict(ls="none", marker="D", ms=3.2, color=style.INK)
    bars = dict(fmt="none", ecolor="0.55", elinewidth=0.5, capsize=0)
    unit = f"({style.STRAIN_UNIT})"

    circled = dict(ls="none", marker="o", ms=7.5, mfc="none", mec=style.INK, mew=0.8)    # the station of Fig. 3b

    def headroom(ax, lo, hi, top=0.30, bottom=0.06):
        ax.set_ylim(lo - bottom * (hi - lo), hi + top * (hi - lo))

    # (a) D along the line: measured, and the hybrid model at vertical degree 1 and 4
    x, cov = on.dist.to_numpy(), on.covered.to_numpy()
    sel = (t.online & (t.site != UNSAMPLED)).to_numpy()
    axa.axhline(0.0, color=style.INK_MUTED, lw=0.6, zorder=1)
    handles = [Line2D([], [], **diamond, label="measured"),
               Line2D([], [], **ring, label=f"measured, samples cover < {COVER_MIN:.0%} of the window")]
    for k, degree in enumerate(MODEL_DEGREES):
        colour, marker = style.CATEGORICAL[k], style.MARKERS[k]
        axa.plot(x, cols[degree]["D"][sel], color=colour, marker=marker, ms=2.6, markevery=(2 * k, 4), zorder=2 + k)
        handles.append(Line2D([], [], color=colour, marker=marker, ms=2.6, label=f"model, vertical degree {degree}"))
    axa.errorbar(x, on.D, yerr=on.sD, zorder=4, **bars)
    axa.plot(x[cov], on.D[cov], zorder=5, **diamond)
    axa.plot(x[~cov], on.D[~cov], zorder=5, **ring)
    headroom(axa, (on.D - on.sD).min(), (on.D + on.sD).max())
    axa.margins(x=0.01)
    axa.set_xlabel("Distance along the ApRES line (km)")
    axa.set_ylabel(f"Change with depth, $D$\n{unit}")
    f3 = on[on.site == FIG3B].iloc[0]
    axa.plot(f3.dist, f3.D, zorder=6, **circled)

    # (b) D against the mean strain rate: larger in magnitude at depth where the two have the same sign
    u = t[t.site != UNSAMPLED]
    x0, x1 = u.eps.min() - 0.06 * np.ptp(u.eps), u.eps.max() + 0.10 * np.ptp(u.eps)
    headroom(axb, (u.D - u.sD).min(), (u.D + u.sD).max(), bottom=0.17)      # the counts go under the points
    axb.set_xlim(x0, x1)
    y0, y1 = axb.get_ylim()
    axb.fill_between([x0, 0.0], y0, 0.0, color=SHADE, lw=0, zorder=0)
    axb.fill_between([0.0, x1], 0.0, y1, color=SHADE, lw=0, zorder=0)
    axb.axhline(0.0, color=style.INK_MUTED, lw=0.6, zorder=1)
    axb.axvline(0.0, color=style.INK_MUTED, lw=0.6, zorder=1)
    axb.errorbar(u.eps, u.D, yerr=u.sD, zorder=2, **bars)
    axb.plot(u.eps[u.covered], u.D[u.covered], zorder=3, **diamond)
    axb.plot(u.eps[~u.covered], u.D[~u.covered], zorder=3, **ring)
    q = out["growth_with_depth"]["without the unsampled station"]["quadrants"]
    for (xa, ya, ha, va), key in zip(((0.04, 0.03, "left", "bottom"), (0.26, 0.92, "left", "center"),
                                      (0.96, 0.92, "right", "center"), (0.96, 0.03, "right", "bottom")), q):
        axb.text(xa, ya, f"$n$ = {q[key]}", transform=axb.transAxes, ha=ha, va=va, fontsize=style.FS_TICK)
    axb.set_xlabel(f"Mean strain rate {unit}")
    axb.set_ylabel(f"$D$ {unit}")
    axb.plot(f3.eps, f3.D, zorder=6, **circled)
    handles.append(Patch(facecolor=SHADE, edgecolor="none", label="strain rate larger in magnitude at depth"))

    # (c) the degree-3 against the degree-2 coefficient, and the ratios of the three shear profiles
    lim_x = 1.08 * (u.c2.abs() + u.s2).max()
    axc.axvline(0.0, color=style.INK_MUTED, lw=0.6, zorder=1)
    headroom(axc, (u.c3 - u.s3).min(), (u.c3 + u.s3).max())
    end = 0.70 * lim_x                                      # the lines stop where their names are written
    for power, ls in zip(POWERS, ("-", "--", ":")):
        r = shp[power]["c3_over_c2"]
        axc.plot([-lim_x, end], [-r * lim_x, r * end], color=style.INK, lw=0.7, ls=ls, zorder=1.5)
        axc.text(end + 0.03 * lim_x, r * end, f"$p$ = {power}", ha="left", va="center", fontsize=style.FS_TICK)
    axc.errorbar(u.c2, u.c3, xerr=u.s2, yerr=u.s3, zorder=2, **bars)
    axc.plot(u.c2[u.covered], u.c3[u.covered], zorder=3, **diamond)
    axc.plot(u.c2[~u.covered], u.c3[~u.covered], zorder=3, **ring)
    axc.set_xlim(-lim_x, 1.12 * lim_x)                      # room for the names of the lines
    r3 = out["coefficients"]["c3_on_c2"]
    axc.text(0.96, 0.92, rf"$\rho$ = {r3['spearman']:.2f}", transform=axc.transAxes, ha="right", va="center",
             fontsize=style.FS_TICK)
    axc.plot(f3.c2, f3.c3, zorder=6, **circled)
    axc.set_xlabel(r"Degree-2 coefficient, $c_2$ (m yr$^{-1}$)")
    axc.set_ylabel(r"$c_3$ (m yr$^{-1}$)")

    # (d) how alike two stations are, by their separation (the covered stations of the line)
    co = coh["line, covered"]
    lag = np.array([g["lag_km"] for g in co["D"]["structure"]])
    axd.axhline(1.0, color=style.INK_MUTED, lw=0.6, zorder=1)
    top = 0.0
    for k, (name, label) in enumerate((("eps", "mean strain rate (d)"), ("D", "$D$ (d)")), start=2):
        colour, marker = style.CATEGORICAL[k], style.MARKERS[k]
        gamma = np.array([g["gamma"] for g in co[name]["structure"]])
        axd.plot(lag, gamma, color=colour, marker=marker, zorder=3)
        handles.append(Line2D([], [], color=colour, marker=marker, label=label))
        top = max(top, gamma.max())
    errors = np.array([g["gamma_errors"] for g in co["D"]["structure"]])
    axd.plot(lag, errors, color=colour, marker=marker, ls="--", mfc="white", mew=0.7, zorder=2)
    handles.append(Line2D([], [], color=colour, marker=marker, ls="--", mfc="white", mew=0.7,
                          label="$D$, from its errors alone (d)"))
    axd.set_xscale("log")
    axd.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20]))    # named ticks, as in bed_relief.py (b)
    axd.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axd.xaxis.set_minor_locator(NullLocator())
    axd.set_ylim(0.0, 1.32 * top)
    axd.set_yticks(np.arange(0.0, 1.32 * top, 0.5))
    axd.set_xlabel("Separation of two stations (km)")
    axd.set_ylabel("Semivariance / variance")

    for ax in (axa, axb, axc, axd):                         # one baseline for the x labels (layer_advection.py)
        ax.xaxis.label.set_verticalalignment("baseline")
        ax.xaxis.labelpad += 0.68 * style.FS_LABEL
    narrow = axb.get_position()
    for ax, letter in zip((axa, axb, axc, axd), "abcd"):
        pos = ax.get_position()
        style.panel_letter(ax, letter, x=0.13 * narrow.width / pos.width,
                           y=1 - 0.08 * narrow.height / pos.height)
    order = ([handles[k] for k in (0, 1, 4, 2, 3)] + [Line2D([], [], **circled, label="station of Fig. 3b")]
             + handles[5:])
    style.bottom_legend(fig, order, ncol=3, y=LEGEND_IN / height, frameon=False, center_on=[axa])
    style.save(fig, HERE / "depth_structure.png")


def main():
    window, t, covs = fits()
    shp = shapes(window)
    use = t[t.site != UNSAMPLED]
    on = t[t.online & (t.site != UNSAMPLED)].reset_index(drop=True)
    tests, rejected = shape_tests(t, covs, shp)
    model, cols = model_structure(t, window)
    rel, along = relations(on, window)
    coh = {"line": coherence(on), "line, covered": coherence(on[on.covered].reset_index(drop=True))}
    f3 = t[t.site == FIG3B].iloc[0]
    short = t[(t.cover < COVER_MIN)].sort_values("cover")
    out = {
        "window": [float(v) for v in window],
        "units": "strain rates and D in 1e-3 / yr; coefficients in m / yr; distances in km",
        "station_sets": {
            "all": dict(n=len(t), what="the paper's fitted stations", used_for="growth, shape tests, significant "
                                                                               "coefficients"),
            "without the unsampled station": dict(n=len(use), what=f"all but {UNSAMPLED}",
                                                  used_for="growth, best single power, c3 and c4 on c2, model"),
            "covered": dict(n=int(t.covered.sum()), what=f"samples reach {COVER_MIN:.0%} of the window",
                            used_for="growth, shape tests"),
            "line": dict(n=len(on), what=f"stations of the ApRES line (not LTG, Lake1) but {UNSAMPLED}",
                         used_for="coherence, relations, radar layer slopes, short scale"),
            "line, covered": dict(n=int(on.covered.sum()), used_for="coherence"),
            "line, under the radar": dict(n=rel["n_under_the_radar"],
                                          what=f"the track of the radar flight within {TRACK_NEAR_M:.0f} m",
                                          used_for="radar layer slopes, again"),
            "line, well sampled": dict(n=int((on.covered & (on.sD < SIGMA_D_MAX)).sum()),
                                       what=f"covered and standard error of D below {SIGMA_D_MAX}",
                                       used_for="short scale")},
        "shapes": {f"p = {p}": v for p, v in shp.items()},
        "growth_with_depth": {"all": growth(t), "without the unsampled station": growth(use),
                              "covered": growth(t[t.covered])},
        "fig3b_station": dict(
            site=FIG3B, **{k: float(f3[k]) for k in ("dist", "H", "cover", "share", "eps", "s_eps", "e_up", "e_lo",
                                                     "D", "sD", "c2", "s2", "c3", "s3", "c4", "s4")},
            D_over_sigma=float(f3.D / f3.sD), lower_half_over_upper_half=float(f3.e_lo / f3.e_up)),
        "shape_tests": tests, "coefficients": coefficients(t, shp), "coherence": coh, "model": model,
        "relations": rel,
        "coverage_flags": dict(
            note="fits extrapolated beyond the deepest sample; they pass the paper's screen and count among its "
                 "stations.  An issue for the apres-strain-pipeline: not changed here.",
            stations=[dict(site=r.site, cover=float(r.cover), n_upper=int(r.n_upper), n_lower=int(r.n_lower),
                           shear_share=float(r.share), resolved=bool(r.resolved)) for r in short.itertuples()])}
    (HERE / "depth_structure.json").write_text(json.dumps(out, indent=1) + "\n")

    tab = t.copy()
    for name in rejected:
        tab["rejects " + name.split(":")[0]] = rejected[name].to_numpy()
    for k, c in cols.items():
        tab[f"D_model_degree{k}"], tab[f"eps_model_degree{k}"] = c["D"], c["eps"]
    extra = pd.DataFrame(dict(site=on.site, bed_slope_along_flow=along["bed_slope"], ssa_basal_drag_kPa=along["tau_b"],
                              integral_of_D_m_yr=along["integral"],
                              eps_highpassed=highpass(on.dist.to_numpy(), on.eps.to_numpy(), HIGHPASS_KM[0])))
    tab.merge(extra, on="site", how="left").to_csv(HERE / "depth_structure_stations.csv", index=False,
                                                   float_format="%.6g")
    report(out)
    figure(t, on, cols, coh, shp, out)


if __name__ == "__main__":
    main()
