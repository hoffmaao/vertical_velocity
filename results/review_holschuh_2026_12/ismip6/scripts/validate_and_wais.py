import sys
import numpy as np
import pandas as pd
from scipy.io import loadmat

def cellstr(c):
    return np.array([str(v[0]) if v.size else '' for v in c[:, 0]], dtype=object)

for name, f in [('Thwaites', sys.argv[1]), ('PineIsland', sys.argv[2])]:
    m = loadmat(f)
    clim = cellstr(m['climatemodel_results'])
    slr = -m['individual_results_limnsw_timeseries'][:, -1]
    print(f'{name}: mean 2100 over all 210 rows = {slr.mean():.2f} mm; excluding CNRM-ESM ({(clim!="CNRM-ESM").sum()} rows) = {slr[clim!="CNRM-ESM"].mean():.2f} mm')

STRESS = {'AWI': 'Hybrid', 'DOE': 'HO', 'ILTS_PIK': 'Hybrid', 'IMAU': 'Hybrid', 'JPL1': 'SSA',
          'LSCE': 'Hybrid', 'NCAR': 'L1L2', 'PIK': 'Hybrid', 'UCIJPL': 'HO', 'ULB': 'Hybrid',
          'UTAS': 'Stokes', 'VUB': 'SIA+SSA', 'VUW': 'Hybrid', 'CPOM': 'n/a (not in Seroussi2020)'}
CLASS = {'SSA': 'SSA', 'Hybrid': 'SIA+SSA hybrid', 'SIA+SSA': 'SIA+SSA hybrid', 'HO': 'HO/L1L2/FS',
         'L1L2': 'HO/L1L2/FS', 'Stokes': 'HO/L1L2/FS'}
df = pd.read_csv(sys.argv[3])
ais = df[(df.ice_source == 'AIS') & (df.publication == 'Seroussi2020')]
for exp in ['exp05', 'exp01']:
    sub = ais[(ais.exp_id == exp) & (ais.region == 'WAIS')].copy()
    sub['stress'] = sub.group.map(STRESS)
    sub['cls'] = sub.stress.map(CLASS)
    sub['mm2100'] = sub.y2100 * 10.0  # cm -> mm
    print(f'\nWAIS {exp} (2100, mm SLE rel. ctrl_proj, + = loss), n={len(sub)}:')
    print(sub[['group', 'model', 'stress', 'mm2100']].sort_values('mm2100').to_string(index=False))
    for c, g in sub.groupby('cls'):
        print(f'   {c:16s} n={len(g):2d} mean={g.mm2100.mean():6.1f} median={g.mm2100.median():6.1f} min={g.mm2100.min():6.1f} max={g.mm2100.max():6.1f}')
