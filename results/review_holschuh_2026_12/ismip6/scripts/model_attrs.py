import sys
import numpy as np
from scipy.io import loadmat
m = loadmat(sys.argv[1])
pre = 'training_'
def cs(k):
    return [str(v[0]) if v.size else '' for v in m[pre + k][:, 0]]
ice = cs('icelong'); init = cs('initmet'); sl = cs('sliding'); gl = cs('glmelt'); mp = cs('meltparam')
res = m[pre + 'resolution'][:, 0]
seen = {}
for i, name in enumerate(ice):
    key = name
    attrs = (init[i], sl[i], gl[i], float(res[i]), mp[i])
    seen.setdefault(key, set()).add(attrs)
for k in sorted(seen):
    print(f'{k:30s}', sorted(seen[k]))
