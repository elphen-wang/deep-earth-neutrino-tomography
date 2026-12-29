"""Summarize the tables and archive the largest independent discrepancies."""
import json,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
def read(k):return json.loads((root/(k+'.json')).read_text())
def compact(r):
    return [round(float(v),5) for v in [r['single'],r['pair_upper'],r['network']['upper_Gt'],r['excess_pct']]]+[r['single_xy'],r['pair_xy'],r['network']['sites']]
for key in ('sem','s40','shell','smooth','bands','ring','depth4450','depth4000','fixedH','provinces'):
    if (root/(key+'.json')).exists(): print(key,*compact(read(key)))
r=read('sem')
print({k:r[k] for k in ('diag','pair','screen_limit','surviving','refined')})
print({k:r['network'][k] for k in ('depths_m','weights','target_weights','score_gap_Gt')})
for k,v in read('binning').items(): print(k,*compact(v))
ep=read('endpoints')['info']
for k,t in ep.items():
    print(k,'HH, FTT...',t['additional_info'],'corr',t['corr'],'H',t['hawaii'],'Hnull',t['fits'][1]['null_fit'][2])
print('poisson max pct',max(abs(q['delta_pct']) for t in ep.values() for q in t['fits']))
p=read('constraints')
print('local',p['independent']['upper_Gt'],p['independent']['sites'])
print('prior',p['priors'])
for k in ('nonnegative','bounded'):print(k,p[k]['upper'],p[k]['sites'])
print('toys',read('simulation'))
if (root/'diagnostics.json').exists():
 d=read('diagnostics')
 print('joint',d['joint'])
 print('plumes',d['plumes'])
 print('nonlinear max pct',max(abs(q['change_pct']) for k in ep for q in d[k]))
