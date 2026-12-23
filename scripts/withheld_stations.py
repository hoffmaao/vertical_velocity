r"""Do the ApRES strain rates tell the hybrid inversion anything about places it has not seen?  Withheld
stations against assimilated ones along the ApRES line (paper Fig. S9).

    python scripts/withheld_stations.py

(about a minute the first time, while it caches the reduced problem.)

1. The paper's metric on the nonlinear MAPs.  main.tex compares the 100-800 m window mean of eps_zz at the
   85 stations on the line with the hybrid MAP that assimilated them and with the SSA MAP.  The
   hybrid inverted from surface velocity alone (profiles_hybrid_noapres.npz) has seen
   no station.  The window mean is mostly the horizontal divergence, which SSA has too; the depth gradient of
   eps_zz across the window is the part of the profile the hybrid gives its shear and SSA cannot (SSA's
   eps_zz is uniform in depth), so it is compared as well: a weighted straight line through the assimilated
   samples of each station, and through the model profile at the same depths.

2. A linearized hold-out at the velocity-only MAP of the footprint experiment (scripts/apres_footprint.py,
   results/footprint/), which adds the 514 assimilated samples of 87 stations to that MAP's Laplace
   posterior exactly.  The hybrid's velocity is linear in zeta, so eps_zz is too, and the samples
   constrain r = 174 numbers through the whitened Jacobian J~ = U S V^T.  With e the whitened residual at
   the velocity-only MAP and K = J~ Gamma_v J~^T = U B U^T (B = S V^T Gamma_v V S, from the footprint's
   exact solves X = Gamma_v V), assimilating the samples S of some stations changes the model at the
   others, H, by

       e^_H = K_HS (K_SS + f^2 I)^-1 e_S          (the linearized MAP update, seen at H)

   which is what re-inverting without the stations H would give, to first order.  Designs: each station
   left out alone; contiguous blocks of 2, 5, 10 and 20 km of the line left out in turn; the two lake
   stations 18-23 km off the line.  f = 1 is the stated errors (the weights the inversion uses); the
   inflated f = sqrt(chi2 / N) of the velocity + ApRES MAP gives the data less weight.  The linearization
   leaves chi2 12608 where the nonlinear velocity + ApRES MAP leaves 10335 (footprint.json).

Needs data/apres_pipeline_v3.h5 (prepare_apres_v3.py), results/footprint/ (the 174 exact solves of
apres_footprint.py) and results/paper/profiles_{ssa,hybrid,hybrid_noapres}.npz (paper_extract_profiles.py at
the stations of the v3 product, with --noapres for the last).  The --noapres option of
paper_extract_profiles.py and the v3 station set are not in the repository yet; they come with the separate
pull request that adds the other inputs.
Writes results/paper/withheld_stations.{json,npz}, the cache withheld_stations_cache.npz beside them, and
figures/paper/withheld_stations.{png,pdf}.
"""
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FOOT = ROOT / "results" / "footprint"
PAPER = ROOT / "results" / "paper"
FIGURES = ROOT / "figures" / "paper"
CACHE = PAPER / "withheld_stations_cache.npz"
APRES_FILE = ROOT / os.environ.get("VV_APRES_FILE", "data/apres_pipeline_v3.h5")     # the assimilated product
BLOCKS_KM = (2.0, 5.0, 10.0, 20.0)
FIG_BLOCK_KM = 10.0                     # the hold-out drawn along the line in (a)
DIST_BINS_KM = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 30.0)     # distance from a withheld station to the nearest assimilated one
OFFLINE_KM = 3.0                        # stations farther from the line have no place on its along-line axes
sys.path[:0] = [str(ROOT / "scripts")]
import matplotlib                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                         # noqa: E402
from matplotlib.lines import Line2D                     # noqa: E402

import figstyle as fs                                   # noqa: E402
import paper_figures as pf                              # noqa: E402  (WINDOW, window_mean)


def line(x, y, w):
    """Weighted least-squares line: (value at the weighted mean x, slope)."""
    xm = np.sum(w * x) / np.sum(w)
    A = np.column_stack([np.ones_like(x), x - xm]) * np.sqrt(w)[:, None]
    return np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)[0]


def corr(model, ref):
    """Pearson r, or None where the model does not vary on the scale of the reference (SSA's eps_zz is
    uniform in depth, so its depth gradient is zero up to rounding)."""
    if model.std() <= 1e-6 * ref.std():
        return None
    return float(np.corrcoef(model, ref)[0, 1])


SEPARATION_KM = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0)


def correlogram(s_km, v):
    """Correlation of v between stations, by their separation along the line."""
    i, j = np.triu_indices(len(v), 1)
    sep = np.abs(s_km[i] - s_km[j])
    a = (v - v.mean()) / v.std()
    out = []
    for lo, hi in zip(SEPARATION_KM[:-1], SEPARATION_KM[1:]):
        k = (sep >= lo) & (sep < hi)
        out.append(dict(km=[lo, hi], pairs=int(k.sum()), r=float(np.mean(a[i[k]] * a[j[k]]))))
    return out


# ---------------------------------------------------------------------------------------------
# 1. the nonlinear MAPs, as main.tex measures them
# ---------------------------------------------------------------------------------------------
MODELS = {"SSA": "ssa", "hybrid, velocity + ApRES (assimilated)": "hybrid",
          "hybrid, velocity only (withheld)": "hybrid_noapres"}


def nonlinear_maps():
    """Window means and depth gradients at the stations on the line: observed and the three MAPs."""
    prof = {k: dict(np.load(PAPER / f"profiles_{v}.npz")) for k, v in MODELS.items()}
    names = list(prof["SSA"]["station"])
    assert all(list(p["station"]) == names for p in prof.values()), "station order differs"
    rows = []
    with h5py.File(str(APRES_FILE), "r") as f:
        for i, nm in enumerate(names):
            g = f[f"sites/{nm}"]
            H = float(g.attrs["H_used"])
            depth, eps, sig = g["depth"][...], g["eps_zz"][...], g["eps_sigma"][...]
            w = (np.isfinite(eps) & np.isfinite(sig) & (sig > 0)
                 & (depth >= pf.WINDOW[0]) & (depth <= pf.WINDOW[1]))
            if not w.any():
                continue
            stride = max(1, int(w.sum()) // 5)          # the samples the inversion saw (pf.apres_sites)
            d, e, s = depth[w][::stride], eps[w][::stride], sig[w][::stride]
            row = dict(xy=prof["SSA"]["xy"][i], obs=pf.window_mean(d, e), obs_grad=line(d / 1e3, e, 1 / s ** 2)[1])
            for k, p in prof.items():
                z_depth = (1 - p["zeta"]) * H
                row[k] = pf.window_mean(z_depth, p["eps_mod"][i])
                at = np.interp(d, z_depth[::-1], p["eps_mod"][i][::-1])
                row[k + " grad"] = line(d / 1e3, at, 1 / s ** 2)[1]
            rows.append(row)
    xy = np.array([r["xy"] for r in rows])
    c = xy.mean(axis=0)
    _, _, vt = np.linalg.svd(xy - c)
    keep = np.abs((xy - c) @ vt[1]) / 1e3 <= OFFLINE_KM     # the lake stations are off the line
    rows = [r for r, k in zip(rows, keep) if k]
    s_km = (xy[keep] - c) @ vt[0] / 1e3
    obs = np.array([r["obs"] for r in rows]) * 1e3                # 10^-3 yr^-1
    g_obs = np.array([r["obs_grad"] for r in rows]) * 1e3         # 10^-3 yr^-1 per km of depth
    out = {"stations": len(rows), "observed_window_mean_sd": float(obs.std()),
           "observed_gradient_per_km": dict(median=float(np.median(g_obs)), sd=float(g_obs.std()),
                                            decreasing_with_depth=float(np.mean(g_obs < 0))),
           "correlogram_observed_window_mean": correlogram(s_km, obs)}
    for k in MODELS:
        m = np.array([r[k] for r in rows]) * 1e3
        g = np.array([r[k + " grad"] for r in rows]) * 1e3
        out[k] = dict(
            window_mean=dict(rms=float(np.sqrt(np.mean((m - obs) ** 2))), bias=float(np.mean(m - obs)),
                             r=corr(m, obs), skill=float(1 - np.mean((m - obs) ** 2) / obs.var())),
            gradient=dict(sd=float(g.std()), rms=float(np.sqrt(np.mean((g - g_obs) ** 2))), r=corr(g, g_obs),
                          same_sign=float(np.mean(np.sign(g) == np.sign(g_obs)))),
            correlogram_window_mean_misfit=correlogram(s_km, m - obs))
    return out


# ---------------------------------------------------------------------------------------------
# 2. the linearized hold-out at the footprint's velocity-only MAP
# ---------------------------------------------------------------------------------------------
def reduced():
    """K = J~ Gamma_v J~^T over the samples and everything else the hold-out needs; cached."""
    red = np.load(FOOT / "reduced.npz")
    sols = sorted(FOOT.glob("sol_v*.npz"))
    stamp = np.array([p.stat().st_mtime_ns for p in [FOOT / "reduced.npz", FOOT / "V.npy", *sols]])
    if CACHE.exists():
        c = np.load(CACHE)
        if c["stamp"].shape == stamp.shape and np.array_equal(c["stamp"], stamp):
            return dict(c)
    V = np.load(FOOT / "V.npy")
    r = V.shape[0]
    if len(sols) != r:
        raise SystemExit(f"{len(sols)} of the footprint's {r} solves are on disk")
    X = np.empty_like(V)
    for k in range(r):
        with np.load(FOOT / f"sol_v{k:03d}.npz") as d:
            X[k] = d["x"]
    s = red["s"][:r]
    C = V @ X.T
    B = s[:, None] * (0.5 * (C + C.T)) * s[None, :]
    K = red["U"] @ B @ red["U"].T
    out = {k: red[k] for k in ("station", "st_xy", "st_on", "st_along", "pts", "eps_obs", "eps_sig",
                               "eps_mod", "chi2_apr_va")}
    out.update(K=0.5 * (K + K.T), stamp=stamp)
    np.savez(CACHE, **out)
    return out


def update(K, e, S, f):
    """The change of the whitened model at every sample when the samples S are assimilated."""
    Kss = K[np.ix_(S, S)] + f * f * np.eye(int(S.sum()))
    return K[:, S] @ np.linalg.solve(Kss, e[S])


def designs(on, along):
    """Held-out station sets of each design, as lists of station indices."""
    out = {"one station": [[j] for j in range(len(on))]}
    for L in BLOCKS_KM:
        k = np.floor(along / L).astype(int)
        out[f"{L:g} km blocks"] = [list(np.flatnonzero(on & (k == b))) for b in np.unique(k[on])]
    out["lake stations"] = [list(np.flatnonzero(~on))]
    return out


def holdout():
    d = reduced()
    st, xy, on, along = d["station"], d["st_xy"], d["st_on"], d["st_along"]
    assert along.max() < 1e3, "st_along is expected in km"
    K, sig, obs = d["K"], d["eps_sig"], d["eps_obs"]
    e = (obs - d["eps_mod"]) / sig
    m, n = len(e), len(xy)
    zeta = d["pts"][:, 2]
    stations = np.arange(n)
    idx = [np.flatnonzero(st == j) for j in stations]

    def window(res):            # observed minus model window mean of each station, 10^-3 yr^-1
        return np.array([np.mean(sig[i] * res[i]) for i in idx]) * 1e3

    def grad(res):              # model minus observed d eps_zz / d zeta of each station, 10^-3 yr^-1
        return np.array([-line(zeta[i], sig[i] * res[i], 1 / sig[i] ** 2)[1] for i in idx]) * 1e3

    obs_win = np.array([np.mean(obs[i]) for i in idx]) * 1e3
    obs_win_sig = np.array([np.sqrt(np.mean(sig[i] ** 2)) for i in idx]) * 1e3    # as paper_figures.window_mean
    obs_grad = np.array([line(zeta[i], obs[i], 1 / sig[i] ** 2)[1] for i in idx]) * 1e3
    out = {"samples": m, "stations": n, "stations_on_line": int(on.sum()),
           "f": {"stated": 1.0, "inflated": float(np.sqrt(float(d["chi2_apr_va"])))},   # chi2_apr_va = chi2 / N
           "chi2_velocity_only": float(e @ e)}
    arrays = dict(along_km=along, on=on, obs_window=obs_win, obs_window_sigma=obs_win_sig, obs_gradient=obs_grad,
                  velocity_only_window=obs_win - window(e), velocity_only_gradient=obs_grad + grad(e))
    for fname, f in out["f"].items():
        e_in = e - update(K, e, np.ones(m, bool), f)
        res = {"chi2_in_set": float(e_in @ e_in)}
        win_none, win_in, g_none, g_in = window(e), window(e_in), grad(e), grad(e_in)
        if fname == "stated":
            arrays.update(in_set_window=obs_win - win_in, in_set_gradient=obs_grad + g_in)
        pooled = []
        for design, folds in designs(on, along).items():
            held, dist = [], []
            e_out = e.copy()
            for H_st in folds:
                if not H_st:
                    continue
                H = np.isin(st, H_st)
                e_out[H] = (e - update(K, e, ~H, f))[H]
                rest = xy[np.setdiff1d(stations, H_st)]
                for j in H_st:
                    held.append(j)
                    dist.append(float(np.min(np.hypot(*(rest - xy[j]).T))) / 1e3)
            held = np.array(held)
            win_out, g_out = window(e_out)[held], grad(e_out)[held]
            sel = on[held] if on[held].any() else np.ones(len(held), bool)   # the line, or the lakes
            samp = np.isin(st, held)
            chi2 = dict(velocity_only=float(e[samp] @ e[samp]), in_set=float(e_in[samp] @ e_in[samp]),
                        out_of_set=float(e_out[samp] @ e_out[samp]))
            chi2["share_of_in_set_gain"] = ((chi2["velocity_only"] - chi2["out_of_set"])
                                            / (chi2["velocity_only"] - chi2["in_set"]))
            rms = lambda a: float(np.sqrt(np.mean(a[sel] ** 2)))      # noqa: E731
            q = dict(stations=len(held), nearest_assimilated_km_median=float(np.median(dist)), chi2=chi2,
                     window_mean_rms=dict(velocity_only=rms(win_none[held]), in_set=rms(win_in[held]),
                                          out_of_set=rms(win_out)))
            if sel.sum() > 2:
                go = obs_grad[held][sel]
                q["gradient_r"] = dict(velocity_only=corr(go, go + g_none[held][sel]),
                                       in_set=corr(go, go + g_in[held][sel]), out_of_set=corr(go, go + g_out[sel]))
            res[design] = q
            if fname == "stated":
                arrays[f"{design}_held"] = held
                arrays[f"{design}_nearest_km"] = np.array(dist)
                arrays[f"{design}_out_window"] = obs_win[held] - win_out
                arrays[f"{design}_out_gradient"] = obs_grad[held] + g_out
            if design != "lake stations":
                pooled += zip(np.array(dist)[sel], win_none[held][sel] ** 2, win_in[held][sel] ** 2, win_out[sel] ** 2)
        # every withheld case on the line, pooled over the designs, by the distance to the nearest assimilated station
        p = np.array(pooled)
        kept = lambda k: float((p[k, 1].sum() - p[k, 3].sum()) / (p[k, 1].sum() - p[k, 2].sum()))   # noqa: E731
        res["by_distance"] = [dict(km=[lo, hi], cases=int(k.sum()), median_km=float(np.median(p[k, 0])),
                                   rms=dict(velocity_only=float(np.sqrt(p[k, 1].mean())),
                                            in_set=float(np.sqrt(p[k, 2].mean())),
                                            out_of_set=float(np.sqrt(p[k, 3].mean()))),
                                   share_of_in_set_gain=kept(k))
                              for lo, hi in zip(DIST_BINS_KM[:-1], DIST_BINS_KM[1:])
                              for k in [(p[:, 0] >= lo) & (p[:, 0] < hi)]]
        res["beyond_2_km"] = dict(cases=int((p[:, 0] >= 2).sum()), share_of_in_set_gain=kept(p[:, 0] >= 2))
        out[fname] = res
    return out, arrays


# ---------------------------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------------------------
# The paper's series colours: the hybrid with ApRES blue squares and the velocity-only hybrid black (Figs. 4, S5
# and S7; plot_ismip7_suite.CONFIGS; dashed, as its grounding line in Fig. S5), the ApRES black diamonds with grey
# 1-sigma bars (Fig. S4).  Green and purple already stand for the strain rates of the surface-velocity products
# (Fig. S4b) and green also for the apparent deflection (Fig. S8), so the withheld stations get the first colour of
# the same (tab10) family that no figure of the paper uses, with a marker no other series has.
ORANGE = "#ff7f0e"
VELOCITY_ONLY_DASH = (0, (4, 2))
WITHHELD_MARKER = "h"


def figure(ho, a):
    fs.apply_rc()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(fs.FULL, 2.6), width_ratios=(1.55, 1.0),
                                     layout="constrained")
    on = a["on"]
    s = a["along_km"][on]
    order = np.argsort(s)
    key = f"{FIG_BLOCK_KM:g} km blocks"
    out_w = np.full(len(on), np.nan)
    out_w[a[f"{key}_held"]] = a[f"{key}_out_window"]
    ax_a.axhline(0, color=fs.GREY, lw=0.8, zorder=1)
    for b in np.arange(FIG_BLOCK_KM, s.max(), FIG_BLOCK_KM):
        ax_a.axvline(b, color=fs.GREY, lw=0.5, ls=":", zorder=1)
    ax_a.plot(s[order], a["velocity_only_window"][on][order], color=fs.BLACK, ls=VELOCITY_ONLY_DASH, zorder=2)
    ax_a.plot(s[order], out_w[on][order], color=ORANGE, marker=WITHHELD_MARKER, ms=3.0, markevery=4, zorder=3)
    ax_a.plot(s[order], a["in_set_window"][on][order], color=fs.BLUE, marker="s", ms=3.0, markevery=4, zorder=4)
    ax_a.errorbar(s, a["obs_window"][on], yerr=a["obs_window_sigma"][on], fmt="d", ms=3.0, color=fs.BLACK,
                  ecolor="0.6", elinewidth=0.6, capsize=0, zorder=5)
    ax_a.set(xlabel="Distance along the line (km)", xlim=(s.min() - 1, s.max() + 1),
             ylabel=r"$\dot\varepsilon_{zz}$, 100$-$800 m mean" "\n" r"($10^{-3}$ yr$^{-1}$)")
    ax_a.text(0.985, 0.04, f"withheld: each {FIG_BLOCK_KM:g} km stretch (dotted) in turn",
              transform=ax_a.transAxes, ha="right", va="bottom", fontsize=plt.rcParams["xtick.labelsize"],
              bbox=dict(facecolor="white", edgecolor="none", pad=1.0), zorder=6)
    fs.grid(ax_a)

    # (b) the misfit at the withheld stations, binned by the distance to the nearest assimilated ApRES station,
    # against that of the same stations with every station assimilated and with none
    bins = ho["stated"]["by_distance"]
    x = [b["median_km"] for b in bins]
    ax_b.plot(x, [b["rms"]["velocity_only"] for b in bins], color=fs.BLACK, ls=VELOCITY_ONLY_DASH, zorder=2)
    ax_b.plot(x, [b["rms"]["in_set"] for b in bins], color=fs.BLUE, marker="s", ms=3.0, zorder=3)
    ax_b.plot(x, [b["rms"]["out_of_set"] for b in bins], color=ORANGE, marker=WITHHELD_MARKER, ms=3.5, zorder=4)
    ax_b.set(xlabel="Distance to nearest assimilated station (km)", xlim=(0, 1.08 * max(x)),
             ylabel=r"rms misfit ($10^{-3}$ yr$^{-1}$)", ylim=(0, None))
    fs.grid(ax_b)
    fs.panel_letter(ax_a, "a", corner="upper left")
    fs.panel_letter(ax_b, "b", corner="lower right")
    # labelled as in Fig. S4 (paper_figures.LABEL); two columns, filled down
    handles = [Line2D([], [], ls="none", marker="d", ms=3.5, color=fs.BLACK, label=r"ApRES $\pm\sigma$"),
               Line2D([], [], color=fs.BLACK, ls=VELOCITY_ONLY_DASH, label="hybrid (velocity only)"),
               Line2D([], [], color=fs.BLUE, marker="s", ms=3.0, label="hybrid (velocity + ApRES)"),
               Line2D([], [], color=ORANGE, marker=WITHHELD_MARKER, ms=3.0,
                      label="hybrid (velocity + ApRES), stations withheld")]
    fs.top_legend(fig, handles, ncol=2, y=1.0)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fs.save(fig, FIGURES / "withheld_stations")


def main():
    nl = nonlinear_maps()
    ho, arrays = holdout()
    (PAPER / "withheld_stations.json").write_text(json.dumps({"nonlinear_maps": nl, "linearized_holdout": ho}, indent=1))
    np.savez(PAPER / "withheld_stations.npz", **{k.replace(" ", "_"): v for k, v in arrays.items()})

    g = nl["observed_gradient_per_km"]
    print(f"1. Nonlinear MAPs at the {nl['stations']} stations on the line (10^-3 yr^-1; observed window mean "
          f"sd {nl['observed_window_mean_sd']:.2f}; observed depth gradient median {g['median']:+.2f} per km, sd "
          f"{g['sd']:.2f}, eps_zz decreasing with depth at {100 * g['decreasing_with_depth']:.0f}%):")
    fmt = lambda v: "  n/a" if v is None else f"{v:+.2f}"      # noqa: E731
    for k in MODELS:
        w, gr = nl[k]["window_mean"], nl[k]["gradient"]
        print(f"   {k:35s} window mean rms {w['rms']:.2f} bias {w['bias']:+.2f} r {fmt(w['r'])} skill "
              f"{w['skill']:+.2f} | gradient sd {gr['sd']:.2f} rms {gr['rms']:.2f} r {fmt(gr['r'])} same sign "
              f"{100 * gr['same_sign']:.0f}%")
    cg = lambda c: ", ".join(f"{b['km'][0]:g}-{b['km'][1]:g} km {b['r']:+.2f}" for b in c)   # noqa: E731
    print(f"   correlation between stations by separation: observed window mean "
          f"{cg(nl['correlogram_observed_window_mean'])}")
    for k in MODELS:
        print(f"     misfit of {k}: {cg(nl[k]['correlogram_window_mean_misfit'])}")
    print("\n2. Linearized hold-out at the footprint's velocity-only MAP: window-mean rms (10^-3 yr^-1) at the "
          "held-out stations, velocity only / in-set / out-of-set; share of the in-set chi2 gain; gradient r:")
    for fname, f in ho["f"].items():
        print(f"   {fname} errors (f = {f:.2f}), chi2 {ho['chi2_velocity_only']:.0f} -> {ho[fname]['chi2_in_set']:.0f} in-set")
        for design, q in ho[fname].items():
            if not (isinstance(q, dict) and "window_mean_rms" in q):
                continue
            w, gr = q["window_mean_rms"], q.get("gradient_r")
            gtxt = "" if gr is None else (f"; gradient r {fmt(gr['velocity_only'])} / {fmt(gr['in_set'])} / "
                                          f"{fmt(gr['out_of_set'])}")
            print(f"     {design:14s} {q['stations']:2d} held out, nearest assimilated station "
                  f"{q['nearest_assimilated_km_median']:4.1f} km: {w['velocity_only']:.2f} / {w['in_set']:.2f} / "
                  f"{w['out_of_set']:.2f}, {100 * q['chi2']['share_of_in_set_gain']:+.0f}%{gtxt}")
        print("     pooled by the distance to the nearest assimilated station: " + ", ".join(
            f"{b['km'][0]:g}-{b['km'][1]:g} km {100 * b['share_of_in_set_gain']:+.0f}% ({b['cases']})"
            for b in ho[fname]["by_distance"])
            + f"; beyond 2 km {100 * ho[fname]['beyond_2_km']['share_of_in_set_gain']:+.0f}% of the in-set gain")
    figure(ho, arrays)


if __name__ == "__main__":
    main()
