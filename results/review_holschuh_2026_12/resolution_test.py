r"""Does the hybrid model reproduce the change of the vertical strain rate with depth (D) at the scales its mesh can
carry?  Nick Holschuh point 1a (2026-12-22).  Edges near the ApRES line are about 800 m and the velocity is P1, so
the strain rate is constant per triangle: variations of D over less than about two elements are out of reach.

Reads depth_structure_stations.csv (measured D, and the model's D at vertical degree 1, 2 and 4 from
vertical_degree_test.py).  63 well-sampled stations (cover >= 0.9, sD < 0.5).  Gaussian running means along the
line (standard deviation sigma); p from circular shifts of the measured series by 4 or more stations (both ends
wrap), the fraction of shifts with |rho| at least the measured one.

    python results/review_holschuh_2026_12/resolution_test.py      (from the project root)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
SIGMAS = (1.0, 1.5, 3.0)


def main():
    s = pd.read_csv(HERE / "depth_structure_stations.csv")
    s = s[s.online & (s.cover >= 0.9) & (s.sD < 0.5)].sort_values("dist").reset_index(drop=True)
    x = s.dist.to_numpy()

    def rm(v, sig):
        W = np.exp(-0.5 * ((x[:, None] - x[None, :]) / sig) ** 2)
        return (W @ v) / W.sum(1)

    def shift_p(a, b):
        r0 = stats.spearmanr(a, b)[0]
        rs = [stats.spearmanr(np.roll(a, k), b)[0] for k in range(4, len(a) - 4)]
        return float(r0), float(np.mean(np.abs(rs) >= abs(r0))), len(rs)

    D, eps = s.D.to_numpy(), s.eps.to_numpy()
    out = dict(stations=int(len(s)), error_variance_share=float(np.mean(s.sD ** 2) / np.var(D)),
               variance_kept_by_running_mean={str(g): float(np.var(rm(D, g)) / np.var(D)) for g in SIGMAS})
    print(f"{len(s)} stations; share of the variance of D kept by a running mean: "
          + ", ".join(f"sigma {g} km {v:.2f}" for g, v in out["variance_kept_by_running_mean"].items())
          + f" (error variance {out['error_variance_share']:.2f})")
    for k in (1, 2, 4):
        Dm, em = s[f"D_model_degree{k}"].to_numpy(), s[f"eps_model_degree{k}"].to_numpy()
        r = dict(raw_D_spearman=float(stats.spearmanr(D, Dm)[0]))
        for g in (0.75, 1.0, 1.5, 3.0):
            rho, p, nshift = shift_p(rm(D, g), rm(Dm, g))
            rl, pl, _ = shift_p(eps - rm(eps, g), em - rm(em, g))
            r[f"sigma_{g}"] = dict(smoothed_D_spearman=rho, smoothed_D_p=p, shifts=nshift,
                                   local_strain_spearman=rl, local_strain_p=pl)
            print(f"degree {k}, sigma {g} km: smoothed D rho {rho:+.2f} (p {p:.3f} of {nshift} shifts); "
                  f"local strain rho {rl:+.2f} (p {pl:.3f})")
        out[f"degree_{k}"] = r
    (HERE / "resolution_test.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
