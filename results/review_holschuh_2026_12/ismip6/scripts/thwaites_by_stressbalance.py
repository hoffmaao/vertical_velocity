"""Group ISMIP6 (Seroussi et al. 2023 Zenodo 8117513) glacier-scale dynamic mass loss
by stress balance (Seroussi et al. 2020 Table 3). Values: dynamic sea-level contribution
(ivaf change minus grounded SMB change), experiment minus ctrl_proj, mm SLE; sign flipped
so positive = sea-level rise (loss)."""
import sys
import numpy as np
from scipy.io import loadmat

STRESS = {  # Seroussi et al. 2020, Table 3 "Stress balance" column
    'AWI_PISM1': 'Hybrid', 'DOE_MALI': 'HO', 'ILTS_PIK_SICOPOLIS': 'Hybrid',
    'IMAU_IMAUICE1': 'Hybrid', 'IMAU_IMAUICE2': 'Hybrid', 'JPL1_ISSM': 'SSA',
    'LSCE_GRISLI': 'Hybrid', 'NCAR_CISM': 'L1L2', 'PIK_PISM1': 'Hybrid',
    'PIK_PISM2': 'Hybrid', 'UCIJPL_ISSM': 'HO', 'ULB_FETISH16': 'Hybrid',
    'ULB_FETISH32': 'Hybrid', 'UTAS_ElmerIce': 'Stokes', 'VUB_AISMPALEO': 'SIA+SSA',
    'VUW_PISM': 'Hybrid'}
CLASS = {'SSA': 'SSA', 'Hybrid': 'SIA+SSA hybrid', 'SIA+SSA': 'SIA+SSA hybrid',
         'HO': 'HO/L1L2/FS', 'L1L2': 'HO/L1L2/FS', 'Stokes': 'HO/L1L2/FS'}

def cellstr(c):
    out = np.empty(c.shape, dtype=object)
    for idx in np.ndindex(c.shape):
        v = c[idx]; out[idx] = str(v[0]) if v.size else ''
    return out

def load(f):
    m = loadmat(f)
    d = dict(ism=cellstr(m['icesheetmodel_results'])[:, 0],
             cfg=cellstr(m['icesheetmodellong_results'])[:, 0],
             clim=cellstr(m['climatemodel_results'])[:, 0],
             std=m['meltparam_results_binary'][:, 0] == 0,   # 0 = standard (checked below)
             emu=m['emulated_results'][:, -1] == 1,
             slr=-m['individual_results_limnsw_timeseries'][:, -1])  # 85th value = 2100
    # sanity: binary flag vs config suffix
    assert all((c.endswith('_standard')) == s for c, s in zip(d['cfg'], d['std']))
    return d

def summarize(label, vals):
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return f'{label:16s} n=0'
    return (f'{label:16s} n={len(vals):2d} mean={vals.mean():6.2f} median={np.median(vals):6.2f} '
            f'min={vals.min():6.2f} max={vals.max():6.2f}')

files = dict(arg.split('=') for arg in sys.argv[1:])
data = {k: load(v) for k, v in files.items()}

for gname, d in data.items():
    print(f'\n################ {gname}: 2100 dynamic SLR contribution rel. ctrl_proj (mm SLE, + = loss)')
    sim = ~d['emu']
    print('simulated runs:', sim.sum(), 'emulated:', d['emu'].sum())
    # (A) NorESM1-M RCP8.5, standard framework = exp05
    print('\n(A) NorESM1-M RCP8.5, STANDARD melt (exp05), simulated only:')
    sel = sim & d['std'] & (d['clim'] == 'NorESM')
    rows = sorted(zip(d['ism'][sel], d['slr'][sel]), key=lambda t: t[1])
    for mname, v in rows:
        print(f'   {mname:20s} {STRESS[mname]:8s} {v:7.2f}')
    for cls in ['SSA', 'SIA+SSA hybrid', 'HO/L1L2/FS']:
        print('  ', summarize(cls, [v for mname, v in rows if CLASS[STRESS[mname]] == cls]))
    print('  ', summarize('all non-SSA', [v for mname, v in rows if STRESS[mname] != 'SSA']))
    # (B) NorESM1-M RCP8.5, open framework = exp01
    print('\n(B) NorESM1-M RCP8.5, OPEN melt (exp01), simulated only:')
    sel = sim & ~d['std'] & (d['clim'] == 'NorESM')
    rows_o = sorted(zip(d['ism'][sel], d['slr'][sel]), key=lambda t: t[1])
    for mname, v in rows_o:
        print(f'   {mname:20s} {STRESS[mname]:8s} {v:7.2f}')
    # (C) every simulated standard-framework run, per model mean, and per-forcing paired SSA vs HO (ISSM pair)
    print('\n(C) all simulated STANDARD runs: per-model mean over the forcings that model ran')
    sel = sim & d['std']
    for mname in sorted(set(d['ism'][sel])):
        s2 = sel & (d['ism'] == mname)
        cl = list(d['clim'][s2])
        print(f'   {mname:20s} {STRESS[mname]:8s} n={s2.sum():2d} mean={d["slr"][s2].mean():7.2f}  forcings={cl}')
    print('\n(D) paired JPL1_ISSM (SSA) vs UCIJPL_ISSM (HO), standard melt, same forcing, simulated both:')
    for c in sorted(set(d['clim'])):
        a = sim & d['std'] & (d['clim'] == c) & (d['ism'] == 'JPL1_ISSM')
        b = sim & d['std'] & (d['clim'] == c) & (d['ism'] == 'UCIJPL_ISSM')
        if a.sum() == 1 and b.sum() == 1:
            print(f'   {c:10s} SSA={d["slr"][a][0]:7.2f}  HO={d["slr"][b][0]:7.2f}')
    # (E) rank of the SSA model among standard runs for each forcing it ran
    print('\n(E) rank of JPL1_ISSM among simulated STANDARD runs, per forcing (1 = least loss):')
    for c in sorted(set(d['clim'])):
        s2 = sim & d['std'] & (d['clim'] == c)
        if (s2 & (d['ism'] == 'JPL1_ISSM')).sum() == 1:
            v = d['slr'][s2]; names = d['ism'][s2]
            order = np.argsort(v); rank = list(names[order]).index('JPL1_ISSM') + 1
            print(f'   {c:10s} rank {rank:2d} of {s2.sum():2d}; SSA={d["slr"][s2 & (d["ism"]=="JPL1_ISSM")][0]:6.2f}; '
                  f'non-SSA median={np.median(v[names!="JPL1_ISSM"]):6.2f}')

# Thwaites + Pine Island combined (both available)
if 'Thwaites' in data and 'PineIsland' in data:
    t, p = data['Thwaites'], data['PineIsland']
    assert (t['cfg'] == p['cfg']).all() and (t['clim'] == p['clim']).all() and (t['emu'] == p['emu']).all()
    print('\n################ Thwaites + Pine Island, exp05 (NorESM1-M RCP8.5, standard), simulated only:')
    sel = ~t['emu'] & t['std'] & (t['clim'] == 'NorESM')
    rows = sorted(zip(t['ism'][sel], t['slr'][sel] + p['slr'][sel]), key=lambda r: r[1])
    for mname, v in rows:
        print(f'   {mname:20s} {STRESS[mname]:8s} {v:7.2f}')
    for cls in ['SSA', 'SIA+SSA hybrid', 'HO/L1L2/FS']:
        print('  ', summarize(cls, [v for mname, v in rows if CLASS[STRESS[mname]] == cls]))
