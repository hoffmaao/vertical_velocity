"""Nick Holschuh point 1a (2026-12-22), an empirical test: are LOCAL changes in along-flow stretching concentrated in
the upper column, while the regional stretching is shared by the whole column?

    eps_zz(z) = eps_regional (uniform in depth) + eps_local * g(z), g decreasing with depth

Predictions: D = -gamma * eps_local (gamma > 0); no relation to eps_regional; the same sign at thinning and
thickening stations; and how gamma changes with r, the ratio of shear to stretching in the window (shear from the
hybrid model).  The physical reading first attached to this test (a small-perturbation stiffness of Glen's law)
was withdrawn on 2026-12-22: Glen's law has one effective viscosity for every deviatoric stress.  eps_local =
window-mean strain rate minus its Gaussian running mean along the line (sigma 1.5 and 3 km); 63 well-sampled
stations (cover >= 0.9, sigma_D < 0.5); shift-test p from circular shifts.  Model shear: hybrid MAP velocity
profiles across the window (results/paper/velocity_profiles_apres.npz).  Run from the project root.
"""
import numpy as np, pandas as pd
from scipy import stats
s = pd.read_csv('results/review_holschuh_2026_12/depth_structure_stations.csv')
s = s[s.online & (s.cover >= 0.9) & (s.sD < 0.5)].sort_values('dist').reset_index(drop=True)
x = s.dist.values
def runmean(v, sig):
    W = np.exp(-0.5 * ((x[:, None] - x[None, :]) / sig) ** 2); return (W @ v) / W.sum(1)
def shift_p(a, b):
    r0 = stats.spearmanr(a, b)[0]; rs = [stats.spearmanr(np.roll(a, k), b)[0] for k in range(4, len(a) - 4)]
    return r0, np.mean(np.abs(rs) >= abs(r0))
rng = np.random.default_rng(0)
def ts(a, b):
    sl = stats.theilslopes(a, b)[0]
    bs = [stats.theilslopes(a[i], b[i])[0] for i in (rng.integers(0, len(a), len(a)) for _ in range(500))]
    return sl, np.percentile(bs, [2.5, 97.5])
D, eps = s.D.values, s.eps.values
print(f'well-sampled stations: {len(s)}')
for sig in (1.5, 3.0):
    reg = runmean(eps, sig); loc = eps - reg
    r, p = shift_p(D, loc); sl, ci = ts(D, loc)
    r2, p2 = shift_p(D, reg)
    print(f'sigma {sig} km: D vs local strain rho {r:+.2f} (shift p {p:.2f}), slope {sl:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}]; '
          f'D vs regional rho {r2:+.2f} (p {p2:.2f}); local rms {loc.std():.2f}')
    for nm, m in (('thinning', eps < 0), ('thickening', eps > 0)):
        sl_m, ci_m = ts(D[m], loc[m])
        print(f'   {nm:10s} n {m.sum():2d}: slope {sl_m:+.2f} [{ci_m[0]:+.2f},{ci_m[1]:+.2f}]')
# shear-to-stretching ratio from the hybrid profiles in the window
z = np.load('results/paper/velocity_profiles_apres.npz')
sp = np.hypot(z['u'][..., 0], z['u'][..., 1]); d = 1 - z['zeta']
pr = pd.DataFrame({'site': z['station'],
                   'shear': [abs(np.interp(0.06, d[::-1], q[::-1]) - np.interp(0.48, d[::-1], q[::-1])) for q in sp]})
s = s.merge(pr, on='site'); Hw = 0.42 * s.H
s['r'] = 0.5 * s.shear / Hw * 1e3 / np.maximum(abs(s.eps), 0.3)   # epsilon_xz / |epsilon_xx|, 1e-3/yr units
reg = runmean(s.eps.values, 1.5); s['loc'] = s.eps - reg
print(f"window shear strain rate (model) median {np.median(0.5*s.shear/Hw*1e3):.2f} 1e-3/yr; r median {s.r.median():.2f}")
for nm, m in (('r below median', s.r <= s.r.median()), ('r above median', s.r > s.r.median())):
    sl_m, ci_m = ts(s.D.values[m], s['loc'].values[m]); print(f'   {nm}: slope {sl_m:+.2f} [{ci_m[0]:+.2f},{ci_m[1]:+.2f}]')
f3 = s[s.site == 'G2-38-05']
print('Fig 3b station:', f3[['dist', 'eps', 'loc', 'D']].round(2).to_dict('records'))
