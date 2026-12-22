r"""Attribute the change of the vertical strain rate with depth to Glen's law in the higher-order (hybrid) model
(Nick Holschuh point 1a; the user, 2026-12-22).  Reads the solves already done by vertical_degree_test.py
(vertical_degree_apres.npz: the MAP with ApRES at vertical degree 1-4); solves nothing.

At every depth  eps_zz = c * tau_zz',  c = 1 / (2 mu) = A^(1/n) eps_e^(1 - 1/n)  (icepack.models.hybrid.stresses).
A is uniform in depth, so c changes with depth only through the effective strain rate eps_e: ice that deforms
faster (here mostly by shear, which grows toward the bed) is softer for every deviatoric stress (strain weakening).
Between the lower and upper halves of the ApRES window the change splits exactly (products of half-means) into

    D = c_mean * (tau_lo - tau_up)  +  tau_mean * (c_lo - c_up)
        stress term                    strain-weakening term

A cancels from both terms.  eps_e^2 = eps_zz^2 + eps_xz^2 + eps_yz^2 (plane strain for the horizontal part; the
saved profiles hold eps_zz and u, not the full horizontal tensor), shear from the saved velocity profiles.
Measured: the ApRES half-window strain rates (depth_structure.py) with the shear of each model degree.

    python results/review_holschuh_2026_12/stress_attribution.py      (from the project root)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
WINDOW = (0.06, 0.47633986270667267)
MID = 0.5 * sum(WINDOW)
P = 1 - 1 / 3.0                                     # exponent of eps_e in c


def split(e_up, e_lo, s_up, s_lo):
    """Stress and strain-weakening terms for half-window strain rates e and squared shear s."""
    c_up, c_lo = ((e ** 2 + s) ** (P / 2) for e, s in ((e_up, s_up), (e_lo, s_lo)))
    t_up, t_lo = e_up / c_up, e_lo / c_lo
    em = 0.5 * (e_up + e_lo)                         # the shear's part of the weakening: same eps_zz in both halves
    k_up, k_lo = ((em ** 2 + s) ** (P / 2) for s in (s_up, s_lo))
    return (0.5 * (c_lo + c_up) * (t_lo - t_up), 0.5 * (t_lo + t_up) * (c_lo - c_up),
            0.5 * (t_lo + t_up) * (k_lo - k_up), c_lo / c_up, k_up / k_lo)


def main():
    z = np.load(HERE / "vertical_degree_apres.npz")
    st = pd.read_csv(HERE / "depth_structure_stations.csv")
    st = st[st.online & (st.cover >= 0.9) & (st.sD < 0.5)].sort_values("dist")
    idx = {s: i for i, s in enumerate(z["station"])}
    st = st[st.site.isin(idx)].reset_index(drop=True)
    ii = np.array([idx[s] for s in st.site])
    depth = 1 - z["zeta"]
    up, lo = (depth >= WINDOW[0]) & (depth < MID), (depth >= MID) & (depth <= WINDOW[1])
    H = st.H.to_numpy()[:, None]
    m_up, m_lo, mD = (st[c].to_numpy() / 1e3 for c in ("e_up", "e_lo", "D"))
    f3 = int(np.flatnonzero(st.site.to_numpy() == "G2-38-05")[0])
    out = {}
    print(f"{len(st)} well-sampled stations, 1e-3/yr; D = lower minus upper half; terms sum to D")
    for j, k in enumerate(z["vdegree"]):
        eps, u = z["eps"][j][ii], z["u"][j][ii]
        du = np.gradient(u, z["zeta"], axis=1) / H[:, :, None]           # du/dz, 1/yr
        shear2 = 0.25 * (du ** 2).sum(-1)                               # eps_xz^2 + eps_yz^2
        e_up, e_lo = eps[:, up].mean(1), eps[:, lo].mean(1)
        s_up, s_lo = shear2[:, up].mean(1), shear2[:, lo].mean(1)
        res = {}
        for label, a, b in (("model", e_up, e_lo), ("measured", m_up, m_lo)):
            Ts, Tw, Tsh, ratio, visc_shear = split(a, b, s_up, s_lo)
            D = b - a
            larger = np.sign(Tw) == np.sign(a + b)
            res[label] = dict(
                rms_D=1e3 * D.std(), rms_stress=1e3 * Ts.std(), rms_weakening=1e3 * Tw.std(),
                rms_weakening_by_shear=1e3 * Tsh.std(), median_abs_D=1e3 * float(np.median(np.abs(D))),
                median_abs_weakening_by_shear=1e3 * float(np.median(np.abs(Tsh))),
                spearman_D_weakening_by_shear=float(stats.spearmanr(D, Tsh)[0]),
                weakening_strain_larger_at_depth=float(larger.mean()),
                median_compliance_ratio_lower_upper=float(np.median(ratio)),
                median_viscosity_ratio_lower_upper_by_shear=float(np.median(visc_shear)),
                stretching_exceeds_shear=float(np.mean(np.abs(a + b) / 2 > np.sqrt((s_up + s_lo) / 2))),
                spearman_D_stress=float(stats.spearmanr(D, Ts)[0]),
                spearman_D_weakening=float(stats.spearmanr(D, Tw)[0]),
                fig3b=dict(D=1e3 * D[f3], stress=1e3 * Ts[f3], weakening=1e3 * Tw[f3], by_shear=1e3 * Tsh[f3],
                           compliance_ratio=float(ratio[f3])))
        res["shear_strain_rate_median"] = dict(upper=1e3 * float(np.median(np.sqrt(s_up))),
                                               lower=1e3 * float(np.median(np.sqrt(s_lo))))
        out[f"degree_{int(k)}"] = res
        print(f"\ndegree {int(k)}: shear strain rate upper {res['shear_strain_rate_median']['upper']:.2f}, "
              f"lower {res['shear_strain_rate_median']['lower']:.2f}")
        for label in ("model", "measured"):
            r = res[label]
            print(f"  {label:8s} rms D {r['rms_D']:.2f} = stress {r['rms_stress']:.2f} + weakening "
                  f"{r['rms_weakening']:.2f} | rho(D, stress) {r['spearman_D_stress']:+.2f}, rho(D, weakening) "
                  f"{r['spearman_D_weakening']:+.2f} | c_lo/c_up {r['median_compliance_ratio_lower_upper']:.3f} | "
                  f"Fig. 3b D {r['fig3b']['D']:+.2f} = {r['fig3b']['stress']:+.2f} + {r['fig3b']['weakening']:+.2f}"
                  f" (shear part {r['fig3b']['by_shear']:+.2f}) | shear part: median |.| {r['median_abs_weakening_by_shear']:.3f}"
                  f" vs |D| {r['median_abs_D']:.2f}, rho(D, .) {r['spearman_D_weakening_by_shear']:+.2f}")
    out["regimes"] = regimes(z, depth, up, lo)
    (HERE / "stress_attribution.json").write_text(json.dumps(out, indent=1))


def regimes(z, depth, up, lo):
    """Stations where stretching exceeds shear in the window (S) against the others (W): counts of a significant
    D (|D| > 1.96 sD; all 75 fitted stations, the paper's base) larger or smaller in magnitude at depth, and over
    the 63 well-sampled stations the shear-only viscosity reduction of the lower half, the change of tau_zz between
    the halves and the local exponent d ln eps / d ln tau at fixed shear, 1 / (1 - (2/3) eps^2 / (eps^2 + s))."""
    st = pd.read_csv(HERE / "depth_structure_stations.csv")
    idx = {s: i for i, s in enumerate(z["station"])}
    st = st[st.site.isin(idx)].reset_index(drop=True)
    ii = np.array([idx[s] for s in st.site])
    good = (st.online & (st.cover >= 0.9) & (st.sD < 0.5)).to_numpy()
    sig = (np.abs(st.D) > 1.96 * st.sD).to_numpy()
    larger = (np.sign(st.D) == np.sign(st.eps)).to_numpy()
    e_up, e_lo = st.e_up.to_numpy() / 1e3, st.e_lo.to_numpy() / 1e3
    em = 0.5 * (e_up + e_lo)
    q = lambda v: [round(float(x), 3) for x in np.percentile(v, [25, 50, 75, 90])] if len(v) else []  # noqa: E731
    res = {}
    print("\nregimes (S: stretching exceeds shear in the window; counts on all fitted stations, the rest on the "
          "well-sampled; percentiles 25/50/75/90)")
    for j, k in enumerate(z["vdegree"]):
        du = np.gradient(z["u"][j][ii], z["zeta"], axis=1) / st.H.to_numpy()[:, None, None]
        s2 = 0.25 * (du ** 2).sum(-1)
        s_up, s_lo = s2[:, up].mean(1), s2[:, lo].mean(1)
        S = np.abs(em) > np.sqrt(0.5 * (s_up + s_lo))
        k_up, k_lo = ((em ** 2 + s) ** (P / 2) for s in (s_up, s_lo))
        visc_drop = 1 - k_up / k_lo
        tau = [e / (e ** 2 + s) ** (1 / 3) for e, s in ((e_up, s_up), (e_lo, s_lo))]
        dtau = np.abs(tau[1] / tau[0] - 1)
        expo = 1 / (1 - (2 / 3) * em ** 2 / (em ** 2 + 0.5 * (s_up + s_lo)))
        r = {}
        for name, m in (("S", S), ("W", ~S)):
            g = m & good
            r[name] = dict(stations=int(m.sum()), significant=int((m & sig).sum()),
                           significant_larger_at_depth=int((m & sig & larger).sum()),
                           significant_smaller_at_depth=int((m & sig & ~larger).sum()),
                           shear_viscosity_drop_pct=q(100 * visc_drop[g]), tau_change_pct=q(100 * dtau[g]),
                           exponent=q(expo[g]))
        r["all_well_sampled"] = dict(shear_viscosity_drop_pct=q(100 * visc_drop[good]),
                                     tau_change_pct=q(100 * dtau[good]))
        res[f"degree_{int(k)}"] = r
        print(f"degree {int(k)}: " + json.dumps(r))
    return res


if __name__ == "__main__":
    main()
