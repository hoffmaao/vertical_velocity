import sys
import numpy as np
from scipy.io import loadmat
f = sys.argv[1]
m = loadmat(f)
def cellstr(c):
    out = np.empty(c.shape, dtype=object)
    for idx in np.ndindex(c.shape):
        v = c[idx]
        out[idx] = str(v[0]) if v.size else ''
    return out
ism = cellstr(m['icesheetmodel_results'])
isml = cellstr(m['icesheetmodellong_results'])
clim = cellstr(m['climatemodel_results'])
mp = cellstr(m['meltparam_results'])
emu = m['emulated_results']
val = m['individual_results_limnsw_timeseries']
std = m['individual_results_std_timeseries']
mpb = m['meltparam_results_binary']
print('ism col0 unique:', sorted(set(ism[:,0])))
print('isml col0 unique:', sorted(set(isml[:,0])))
print('clim col0 unique:', sorted(set(clim[:,0])))
print('meltparam unique:', sorted(set(mp[:,0])))
print('meltparam_binary unique:', np.unique(mpb))
print('emulated unique:', np.unique(emu)[:10], 'n unique', len(np.unique(emu)))
print('rows constant across years? ism', all((ism[:,0:1]==ism).all(axis=1)), 'clim', all((clim[:,0:1]==clim).all(axis=1)))
print('std==0 rows:', int((std[:,-1]==0).sum()), 'of', std.shape[0])
print('emulated flag col -1 counts:', np.unique(emu[:,-1], return_counts=True))
print('val year85 stats: min %.3f max %.3f mean %.3f' % (val[:,-1].min(), val[:,-1].max(), val[:,-1].mean()))
print('val year1 stats: min %.3f max %.3f mean %.3f' % (val[:,0].min(), val[:,0].max(), val[:,0].mean()))
# first rows sample
for i in range(0, 210, 15):
    print(i, isml[i,0], clim[i,0], mpb[i,0], emu[i,-1], round(val[i,-1],3), round(std[i,-1],3))
