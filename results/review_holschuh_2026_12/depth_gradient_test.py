"""Is the depth dependence of the measured vertical strain rate what ice-flow physics predicts?  (Nick
Holschuh's question 1a: the strain rate grows with depth in Fig. 3b; does that make physical sense?)

    cd scripts && python ../results/review_holschuh_2026_12/depth_gradient_test.py

For every one of the 75 fitted stations: the change of eps_zz with normalized depth zeta = d/H across the
fitting window, measured (the derivative of the paper's degree-4 Legendre fit of w, regressed on zeta over the
window) and modelled by the hybrid model at its MAP state, with the ApRES strain rates assimilated (it fits
them, so agreement is expected) and without them (a prediction from surface velocities and Glen's law
alone, paper_extract_profiles.py --noapres).  The hybrid's horizontal velocity is linear in zeta, so its
eps_zz is linear in depth and the gradient is one number per station.  Positive: eps_zz increases (the
column thickens faster, or thins slower) with depth.

Writes depth_gradient_test.{png,pdf,json} next to this script.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.polynomial import legendre as npleg

sys.path.insert(0, str(Path.cwd()))
import matplotlib                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                         # noqa: E402
from scipy import stats                                 # noqa: E402

import figstyle as fs                                   # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd().parent
PIPE = Path("/media/andrew/wd1/projects/thwaites_ApRES/results/vertical_velocity")
WINDOW = (0.060, 0.476)                                 # the paper's window (layer_advection.py recomputes it)


def eps_fit(row, zeta):
    """eps_zz of the fitted w on the orthonormal shifted-Legendre basis over WINDOW, physical sign."""
    a, b = WINDOW
    xi = (zeta - a) / (b - a)
    x = 2 * xi - 1
    coef = np.array([row[f"c{n}"] * np.sqrt(2 * n + 1) for n in range(5)])
    dw_dx = npleg.legval(x, npleg.legder(coef))       # w as a Legendre series in x
    dw_dd = dw_dx * 2 / ((b - a) * row["thickness_m"])  # x = 2 xi - 1, xi = (d / H - a) / (b - a)
    # The pipeline's w is positive downward (G2-38-05 reaches -4.7 m/yr at 1870 m where the column thins), and
    # its strain rate dw/d(depth) has the sign of the product Fig. S4 compares with the model (87 of 87 stations).
    return dw_dd


def main():
    lf = pd.read_csv(PIPE / "legendre_fits.csv")
    lf = lf[(lf.status == "ok") & lf.passes_screen.astype(bool) & lf.reaches_window.astype(bool)].set_index("site")
    zz = np.linspace(*WINDOW, 50)
    # sign check against the pipeline's depth-uniform rate from the degree-1 term
    chk = [np.sign(np.mean(eps_fit({**r, **{f"c{n}": 0.0 for n in (2, 3, 4)}}, zz))) == np.sign(r["strain_rate_yr"])
           for _, r in lf.iterrows()]
    print(f"sign convention agrees with strain_rate_yr at {sum(chk)} of {len(chk)} stations")
    obs = {s: stats.linregress(zz, eps_fit(r, zz)).slope for s, r in lf.iterrows()}
    mods = {}
    for tag, f in (("with ApRES", "profiles_hybrid.npz"), ("without ApRES", "profiles_hybrid_noapres.npz")):
        z = np.load(ROOT / "results" / "paper" / f)
        st = [str(s) for s in z["station"]]
        depth_frac = 1.0 - z["zeta"]                    # model zeta: 0 bed, 1 surface
        w = (depth_frac >= WINDOW[0]) & (depth_frac <= WINDOW[1])
        mods[tag] = {s: stats.linregress(depth_frac[w], z["eps_mod"][st.index(s)][w]).slope for s in lf.index if s in st}
    sites = [s for s in lf.index if all(s in m for m in mods.values())]
    o = np.array([obs[s] for s in sites]) * 1e3
    out = {"n_stations": len(sites), "observed_gradient_median_1e-3_per_yr": float(np.median(o))}
    pm = {tag: np.array([m[s] for s in sites]) * 1e3 for tag, m in mods.items()}
    # one range for both panels: every model value, and the measured values but the largest few, which are
    # marked on the edge and listed once
    lim = 1.08 * max(max(float(np.abs(v).max()) for v in pm.values()), float(np.percentile(np.abs(o), 95)))
    out_y = np.abs(o) > lim
    fs.apply_rc()
    fig, axs = plt.subplots(1, 2, figsize=(fs.FULL, 3.2), layout="constrained", sharex=True, sharey=True)
    for ax, (tag, p), letter in zip(axs, pm.items(), "ab"):
        r, pr = stats.spearmanr(p, o)
        agree = float(np.mean(np.sign(p) == np.sign(o)))
        out[tag] = {"spearman_rho": float(r), "p": float(pr), "same_sign_fraction": agree,
                    "model_gradient_median_1e-3_per_yr": float(np.median(p))}
        print(f"{tag:14s}: Spearman rho {r:+.2f} (p {pr:.1e}); same sign at {100 * agree:.0f}% of {len(sites)} stations; "
              f"median model gradient {np.median(p):+.3f}, observed {np.median(o):+.3f} (1e-3/yr per unit d/H)")
        ax.plot([-lim, lim], [-lim, lim], color=fs.GREY, lw=0.7, ls="--")
        ax.axhline(0, color=fs.GREY, lw=0.5)
        ax.axvline(0, color=fs.GREY, lw=0.5)
        col = fs.BLUE if tag == "with ApRES" else "k"
        ax.plot(p[~out_y], o[~out_y], "d", ms=3.0, color=col)
        ax.plot(p[out_y], np.sign(o[out_y]) * 0.96 * lim, "^", ms=4.0, color=col)
        ax.set(xlabel=f"hybrid model, {tag}\n" + r"d$\dot\varepsilon_{zz}$/d$(d/H)$ ($10^{-3}$ yr$^{-1}$)",
               xlim=(-lim, lim), ylim=(-lim, lim))
        ax.set_aspect("equal")
        fs.grid(ax)
        fs.panel_letter(ax, letter, corner="upper left")
        ax.text(0.97, 0.03, rf"$\rho$ = {fs.num(r, '+.2f')}, same sign {100 * agree:.0f}%" + "\n"
                + "off scale: " + ", ".join(fs.num(v, ".0f") for v in sorted(o[out_y])),
                transform=ax.transAxes, ha="right", va="bottom", fontsize=fs.FS_TICK,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    axs[0].set_ylabel("ApRES, d" + r"$\dot\varepsilon_{zz}$/d$(d/H)$" + "\n" + r"($10^{-3}$ yr$^{-1}$)")
    fs.save(fig, HERE / "depth_gradient_test")
    (HERE / "depth_gradient_test.json").write_text(json.dumps(out, indent=1))
    print(HERE / "depth_gradient_test.png")


if __name__ == "__main__":
    main()
