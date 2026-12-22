import sys, pandas as pd
f = sys.argv[1]
df = pd.read_csv(f)
print(df.shape)
ais = df[df.ice_source == 'AIS']
print('AIS rows', ais.shape)
print('regions', ais.region.unique())
print('groups/models:')
print(ais.groupby(['group','model']).size().to_string())
print('exp_ids', sorted(ais.exp_id.unique()))
print('GCM', ais.GCM.unique())
print('scenario', ais.scenario.unique())
print('melt', sorted(ais.melt.dropna().unique())[:50])
print('collapse', ais.collapse.unique())
print('publication', ais.publication.unique() if 'publication' in ais else None)
print('resolution', ais.resolution.unique())
