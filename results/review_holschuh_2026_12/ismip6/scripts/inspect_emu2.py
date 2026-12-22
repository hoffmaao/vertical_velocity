import sys, pandas as pd
df = pd.read_csv(sys.argv[1])
ais = df[df.ice_source == 'AIS']
print('melt values', sorted(ais['melt'].dropna().unique()))
print('collapse', ais['collapse'].unique())
print('publication', ais['publication'].unique())
print('resolution', ais['resolution'].unique())
core = ais[ais.exp_id.isin(['exp01','exp05'])]
pd.set_option('display.width', 250)
print(core[['region','group','model','resolution','exp_id','GCM','scenario','melt','collapse','y2015','y2050','y2100','publication']].sort_values(['exp_id','region','group','model']).to_string())
