import sys
import numpy as np
from scipy.io import loadmat
def cs(c): return np.array([str(v[0]) if v.size else '' for v in c[:, 0]], dtype=object)
for label, f in [('Thwaites', sys.argv[1]), ('PineIsland', sys.argv[2])]:
    m = loadmat(f)
    ism, clim = cs(m['icesheetmodel_results']), cs(m['climatemodel_results'])
    std = m['meltparam_results_binary'][:, 0] == 0
    sim = m['emulated_results'][:, -1] == 0
    slr = -m['individual_results_limnsw_timeseries'][:, -1]
    print(label)
    ratios, higher = [], []
    for c in sorted(set(clim)):
        a = sim & std & (clim == c) & (ism == 'JPL1_ISSM'); b = sim & std & (clim == c) & (ism == 'UCIJPL_ISSM')
        if a.sum() == 1 and b.sum() == 1:
            s, h = slr[a][0], slr[b][0]
            r = h / s if abs(s) > 0.05 else float('nan')
            ratios.append(r)
            higher.append(h > s)
            print(f'   {c:9s} SSA={s:6.2f} HO={h:6.2f} HO-SSA={h-s:6.2f} HO/SSA={r:5.2f}')
    r = np.array(ratios); r = r[np.isfinite(r)]
    print(f'   HO>SSA in {sum(higher)} of {len(higher)} forcings; finite ratios min={r.min():.2f} max={r.max():.2f} median={np.median(r):.2f}')
