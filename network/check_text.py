"""Crosscheck bilingual narrative and supplemental table data against the fit outputs."""
import re,json
from pathlib import Path

D=Path(__file__).resolve().parent
root=D.parents[1]
def get(key):
    return json.loads((D/'frozen'/(key+'.json')).read_text())

primary=get('sem')
angular=get('binning')
controls=get('diagnostics')
fit=get('endpoints')['info']
power=get('simulation')
def s7(r):
    return f" & {r['single']:.3f} & {r['pair_upper']:.3f} & {r['network']['upper_Gt']:.3f} & "+f"$"+f"{r['excess_pct']:.2f}"+r"\%$"
matched_ray=json.loads((D/'comparison/sem.json').read_text())
power_fixed=json.loads((D/'power_layout.json').read_text())
refit=json.loads((D/'refitted.json').read_text())
variations=json.loads((D/'variants.json').read_text())
lateral=json.loads((D/'lateral.json').read_text())
low=json.loads((D.parent/'outputs/low_energy.json').read_text())
for lang in ('','_zh'):
    main=(root/('main'+lang+'.tex')).read_text()
    sm=(root/('Supplement'+lang+'.tex')).read_text()
    abstract=main.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0]
    assert all(f'{v:.2f}' in abstract for v in (primary['pair_upper'],primary['network']['upper_Gt'],
              power_fixed['network']['fixed_90_Gt'],controls['joint'][0]['sigma'][1]))
    assert all(f'{v:.2f}' in main for v in (primary['single'],get('shell')['network']['upper_Gt'],
                    get('ring')['network']['upper_Gt'],get('constraints')['nonnegative']['upper'],
                    fit['pair']['fits'][1]['null_fit'][2]))
    assert f"{primary['excess_pct']:.2f}"+r'\%' in main
    assert all(f"{q['mass']:.0f}" in main for q in controls['plumes'])
    for row in [matched_ray,primary,angular['b24_0'],angular['b48_0']]:
        assert s7(row) in sm,s7(row)
    for key in ('s40','shell','smooth','bands','ring','depth4450','depth4000'):
        v=get(key)
        assert f" & {v['single']:.2f} & {v['pair_upper']:.2f} & {v['network']['upper_Gt']:.2f}" in sm,key
    for row in get('constraints')['priors']:
        assert f"{row['mass_Gt']:.3f}" in sm
    for key in ('nominal','p50','p90'):
        for method in ('gaussian','poisson'):
            assert f"{100*power[key][method]:.2f}"+r'\%' in sm
    assert re.findall(r'\\label\{tab:([^}]+)\}',sm)==[
        'struct','sens','checks','robust','models','power','opt','raystress','paired','fixedphysics']
    assert 'Codex' not in main and 'Codex' not in sm
    for r in (primary['pair']['p90']['mass_Gt'],power_fixed['pair']['fixed_90_Gt'],
              refit['pair'][1]['f_H'],lateral['fit']['network']['upper_Gt']):
        assert f'{r:.2f}' in main,(lang,r)
    t=lateral['fit']
    assert f" & {t['single']:.2f} & {t['pair_upper']:.2f} & {t['network']['upper_Gt']:.2f}" in sm
    assert f"{t['excess_pct']:.2f}"+r'\%' in main and f"{t['excess_pct']:.2f}"+r'\%' in sm
    assert f"{lateral['verification']['diagonal_pairs']:,}" in sm
    assert f"{json.loads((D/'runner_up.json').read_text())['tested']:,}" in sm
    for case,digits in [('ideal',3),('Super-K',3),('DUNE',4)]:
        assert f"{low[case]['increase_pct'][1]:+.{digits}f}" in sm
    q=power_fixed['network']
    for frac in [q['nominal_power'],q['power_at_pair_mass'],*[n/10000 for n in q['poisson_hits_of_10000']]]:
        assert f'{100*frac:.2f}'+r'\%' in sm,(lang,frac)
    assert f"{power_fixed['count_per_Mtyr']:,.0f}" in sm
    fixed=sm.split(r'\label{tab:fixedphysics}')[1].split(r'\end{tabular}')[0]
    keys=('single','pair','multi')
    actual=[s.split(' & ')[1:] for s in fixed.replace(r'\\','').splitlines() if ' & ' in s][1:]
    expected=[[f"{refit[k][j]['local_Gt']:.3f}" for k in keys] for j in (0,1)]
    expected.append([f"{r:.2f}" for r in (primary['single'],primary['pair_upper'],primary['network']['upper_Gt'])])
    for name in ('minerva','lower','mixed_NO','inverted'):
        expected.append([f'{max(variations[name][k]):.2f}' for k in keys])
    assert actual==expected,(actual,expected)
print('Validated both abstracts, profiled minima, physical constraints, S7-S10, nonlinear refits, physics inputs and power.')
