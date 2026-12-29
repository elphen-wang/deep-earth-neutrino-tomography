"""Read-only regression checks for numerical claims in the two manuscript sources."""
import json
import re
from pathlib import Path

import numpy as np

import network_bounds as nb
from observable_names import ordering_cases, steep_bin_fraction

ROOT = Path(__file__).resolve().parents[2]
SITES = ('9,52', '-28,61', '-58,-171', '-13,-150')


def load(name):
    return json.loads((ROOT / 'outputs' / (name+'.json')).read_text())


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def tables(name):
    src = (ROOT.parent / (name+'.tex')).read_text()
    return re.findall(r'\\begin{tabular\*}(.*?)\\end{tabular\*}', src, re.S)


def rows(table):
    return [[v.strip() for v in line.split('&')]
            for line in table.splitlines() if '&' in line and line.endswith('\\\\')]


def numeric_cells(table):
    """Include labels, integers, signs, exponents and multicolumn rows."""
    for line in table.splitlines():
        if line.rstrip().endswith(r'\\'):
            cells = re.split(r'(?<!\\)&', line)
            yield [re.findall(r'[+-]?\d+(?:\.\d+)?', cell) for cell in cells]


def compare_translations():
    pattern = r'\\begin\{tabular\*?\}(.*?)\\end\{tabular\*?\}'
    for stem, count in (('main', 1), ('Supplement', 10)):
        versions = [re.findall(pattern, (ROOT.parent / (stem+s)).read_text(), re.S)
                    for s in ('.tex', '_zh.tex')]
        require(all(len(v) == count for v in versions), f"{stem}: missing table")
        for j, (en, zh) in enumerate(zip(*versions, strict=True), start=1):
            pairs = zip(numeric_cells(en), numeric_cells(zh), strict=True)
            for i, (a, b) in enumerate(pairs, start=1):
                require(a == b, (stem, j, i, a, b))


def check_letter():
    designs = load('semucb_roadmap_results')['archetypes']
    order = ordering_cases(load('referee_checks'))
    fraction = steep_bin_fraction(designs['NextGen_Water_at_OptSite'])
    require(f"{fraction * 100:.1f}" == "69.7", fraction)
    keys = ('ORCA_class_at_ORCA', 'ORCA_class_at_OptSite', 'NextGen_Ice_at_SouthPole',
            'NextGen_Water_at_SWPac', 'NextGen_Water_at_OptSite', 'DW_muCID',
            'HighRes_CID_at_OptSite', 'Ideal_0res_CID_at_OptSite',
            'NextGen_Water_at_13Plume', 'HighRes_CID_at_13Plume')
    for lang in ('main', 'main_zh'):
        cells = rows(tables(lang)[0])[1:]
        for i, (line, key) in enumerate(zip(cells, keys, strict=True)):
            _, site, x, mass, stress = line
            if i == 5:
                exposure = 30000*order['reference_NO'][key]
            else:
                field = 'llsvp_q2' if i < 8 else 'all13_plumes_q1'
                exposure = designs[key]['Mton_yr_3sigma'][field]
            if i not in (0, 2):
                expected = 'SP-26S' if i >= 8 else ('SP-58S' if i == 3 else 'SB-9N')
                require(site == expected, (key, site, expected))
            val, exp = f"{exposure:.2e}".split('e')
            require(val+r'\times10^'+str(int(exp)) in x, (key, exposure, x))
            require(f'{exposure/30000:.3g}' in mass, (key, mass))
            if i < 8:
                digits = len(stress.split('.')[1].split()[0])
                require(f'{exposure/480000:.{digits}f}' in stress, (key, stress))
            if i in (4, 5, 6):
                response = ('DW_noCID', 'DW_muCID', 'HR_fullCID')[i-4]
                require(f"{order['reference_IO'][response]:.3g}" in mass, (key, mass))


def check_facilities(tab):
    data = load('semucb_8fac_results')
    records = list(data['per_facility'].values()) + [data['joint_7fac_upgrade']]
    for j, (row, record) in enumerate(zip(rows(tab)[-9:], records, strict=True)):
        if j < 8:
            single = record['single']
            t, p, hotspots = (single[k] for k in ('tuzo', 'jason', 'all13_plumes'))
            shapes = record['matched_2d_llsvp_q2']
        else:
            t, p, hotspots = (record[k] for k in ('tuzo_marginal_q1', 'jason_marginal_q1',
                                                 'all13_plumes_q1'))
            shapes = record['crosscheck_llsvp_q2']
        targets = [t, p, record['llsvp_q2'], record['plumes_q3'], hotspots,
                   shapes['semucb_weighted'], shapes['s40rts_weighted']]
        for target, cell in zip(targets, row[-7:], strict=True):
            val, exponent = f"{target['T3sigma_yr']:.2e}".split('e')
            require(val+r'\times10^{'+str(int(exponent))+'}' in cell, (j, target, cell))


def check_response(tab):
    data = load('response_checks')
    for label, n, sigma, *cells in rows(tab)[-12:]:
        group = data['high_resolution_cid'] if label == 'CID' else data
        for i, cell in enumerate(cells):
            item = group[n][sigma][('uniform','node')[i % 2]][SITES[i//2]]
            value = (item['ratio_to_16x']['simultaneous_profiled'] if label == 'R'
                     else 1e5*item['0.5']['profiled'])
            require(f'{value:.5f}' in cell, (label, n, sigma, cell, value))


def check_endpoints(tab):
    entries = load('profile_endpoints')
    old = load('referee_checks')['suite1_radial_and_lateral']['model_discrimination_DW_1dof_M30_Gt']
    lines = [row for row in rows(tab) if row[0].startswith('Template test')]
    for flag, line in zip(('fixed','shell'), lines, strict=True):
        for name, cell in zip(old, line[1:], strict=True):
            record = entries[name]
            f = np.array(record['fisher'])
            cols = list(range(2, 5 + int(flag == 'shell')))
            coefs = np.linalg.solve(f[np.ix_(cols, cols)], f[cols])
            projected = f - f[:, cols] @ coefs
            masses = []
            for k, pos in enumerate(('negative', 'stratified', 'thin'), 7):
                m = nb.K/(projected[6,6] + projected[k,k] - 2*projected[6,k])
                np.testing.assert_allclose(m, record[flag][pos], rtol=1e-9)
                masses.append(f'{m:.2f}')
            require(' / '.join(masses) in cell, (name, flag, masses, cell))
            suffix = '_plus_shell' if flag == 'shell' else ''
            for new, key, limit in [('negative','dense_vs_buoyant',.004),
                                    ('thin','dense_vs_thin100km_1p5pct',.008)]:
                require(abs(old[name][key+suffix]/record[flag][new]-1)<limit, (name, key))


def check_network(models, power):
    grids = np.load(ROOT/'outputs/semucb_global_grids.npz')
    ocean = np.load(ROOT/'input_data/etopo1_1deg.npz')
    for (prefix, joint), line in zip([('grid_', 'grid_llsvp_2d'), ('s40_', 's40_llsvp')],
                                     rows(models)[-2:], strict=True):
        b = nb.bounds(grids, ocean, prefix, joint)
        require(b['count']==19105, 'Ocean screen changed')
        ref = [b['single_Gt'], b['bound_Gt'], b['AC']['mass_Gt'], b['support_fit']['mass_Gt']]
        for value, cell in zip(ref, line[1:], strict=True):
            require(f'{value:.2f}' in cell, (prefix, value, cell))
    data = load('network_inputs')['baseline']
    stations = [data[k] for k in ('A','C')]
    full = [np.array(d['full']) for d in stations]
    lateral = list(load('lateral_pair')['fisher'].values())
    scenarios = [[m[:5,:5] for m in full], [lateral[0], lateral[2]], load('angular_pair')['fisher'],
                 [m[:6,:6] for m in full], *[[d[k] for d in stations] for k in ('smooth','split')]]
    for pair, row in zip(scenarios, rows(power)[1:], strict=True):
        result = nb.pair(*map(np.asarray, pair), power=True)
        for d, cell in zip((result, result['p50'], result['p90']), row[1:], strict=True):
            require(f"{d['mass_Gt']:.2f}" in cell, (row[0], d, cell))


if __name__ == '__main__':
    compare_translations()
    check_letter()
    _, facilities, response, robust, models, power, paired = tables('Supplement')
    require(len(rows(paired)) == 5, "Missing truth/fit control rows")
    check_facilities(facilities)
    check_response(response)
    check_endpoints(robust)
    check_network(models, power)
    print("Passed bilingual numeric-cell checks in all 11 tables, facility times, response grid, "
          "profile contrasts, network bounds and power rows.")
