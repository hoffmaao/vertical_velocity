import sys
import numpy as np
from scipy.io import loadmat
STRESS = {'AWI_PISM1': 'Hybrid', 'DOE_MALI': 'HO', 'ILTS_PIK_SICOPOLIS': 'Hybrid', 'IMAU_IMAUICE1': 'Hybrid',
          'IMAU_IMAUICE2': 'Hybrid', 'JPL1_ISSM': 'SSA', 'LSCE_GRISLI': 'Hybrid', 'NCAR_CISM': 'L1L2',
          'PIK_PISM1': 'Hybrid', 'PIK_PISM2': 'Hybrid', 'UCIJPL_ISSM': 'HO', 'ULB_FETISH16': 'Hybrid',
          'ULB_FETISH32': 'Hybrid', 'UTAS_ElmerIce': 'Stokes', 'VUB_AISMPALEO': 'SIA+SSA', 'VUW_PISM': 'Hybrid'}
CLASS = {'SSA': 'SSA', 'Hybrid': 'SIA+SSA hybrid', 'SIA+SSA': 'SIA+SSA hybrid', 'HO': 'HO/L1L2/FS', 'L1L2': 'HO/L1L2/FS', 'Stokes': 'HO/L1L2/FS'}
def cs(c): return np.array([str(v[0]) if v.size else '' for v in c[:, 0]], dtype=object)
COMMON = ['NorESM', 'MIROC', 'CCSM4']
for label, f in [('Thwaites', sys.argv[1]), ('PineIsland', sys.argv[2])]:
    m = loadmat(f)
    ism, clim = cs(m['icesheetmodel_results']), cs(m['climatemodel_results'])
    std = m['meltparam_results_binary'][:, 0] == 0
    sim = m['emulated_results'][:, -1] == 0
    slr = -m['individual_results_limnsw_timeseries'][:, -1]
    print(f'\n{label}: standard melt, simulated, mean over {COMMON} (mm SLE in 2100 rel. ctrl_proj)')
    per = {}
    for mod in sorted(set(ism)):
        sel = sim & std & (ism == mod) & np.isin(clim, COMMON)
        if sel.sum() == len(COMMON):
            per[mod] = slr[sel].mean()
            print(f'   {mod:20s} {STRESS[mod]:8s} {per[mod]:6.2f}')
        elif sel.sum() > 0:
            print(f'   {mod:20s} {STRESS[mod]:8s} (only {sel.sum()} of 3 forcings; excluded)')
    for c in ['SSA', 'SIA+SSA hybrid', 'HO/L1L2/FS']:
        v = np.array([x for k, x in per.items() if CLASS[STRESS[k]] == c])
        print(f'   class {c:16s} n={len(v)} mean={v.mean():6.2f} median={np.median(v):6.2f}')
