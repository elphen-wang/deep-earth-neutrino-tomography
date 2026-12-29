"""Check the actual four documents and, optionally, the English source archive."""
from pathlib import Path
import json
import re
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
INTERNAL = re.compile(r'(?i)(?<![a-z0-9])v[1-9]\d+(?![\w.])|prl-v\d|ray2d-validated|/home/|/Users/|archive[d]? privately|private (?:repository|archive)|upon publication|Codex|OpenAI|GPT-[0-9]|TODO|FIXME|待补|内部存档|发表时公开|\?\?')
public = {'main.tex', 'Supplement.tex', 'refs.bib'}
refs = {}
direct = {}
audit = json.loads((ROOT/'analysis/validation/rates.json').read_text())
depth = json.loads((ROOT/'analysis/validation/depth.json').read_text())
reduced = depth['sem']
assert reduced['original']==reduced['restricted']
local_scores = [f"{z:.2f}" for z in audit["SB"]["Z"]]
designs = [audit[key]['J'] for key in ("pair","network")]
losses = [f'{d["loss_pct"]:.2f}' for d in designs]
corr = [f'{-d["residual_cosine"]:.4f}' for d in designs]
figures_en = {}
for key in ('main', 'Supplement'):
    for suffix in ('', '_zh'):
        stem = key + suffix
        doc = (ROOT/(stem+'.tex')).read_text()
        pdf = ROOT/(stem+'.pdf')
        raw = subprocess.check_output(['pdftotext', '-layout', str(pdf), '-']).decode()
        pages = raw.rstrip('\n\f').split('\f')
        assert all(len(p.strip())>100 for p in pages)
        for source in (doc, raw):
            match = INTERNAL.search(source)
            assert not match, (stem, match)
        assert ('合理请求' if suffix else 'reasonable request') in doc
        assert ('原许可' if suffix else 'licens') in doc
        assert 'Wang:2026code' in doc
        if suffix:
            assert raw.count('地幔')>3
            fonts = subprocess.check_output(['pdffonts', str(pdf)]).decode()
            assert any('Bousung' in f and 'yes yes yes' in f for f in fonts.splitlines())
        cites = {k for s in re.findall(r'\\(?:no)?cite\{([^}]+)\}',doc) for k in s.split(',')}
        direct[stem] = {k for s in re.findall(r'\\cite\{([^}]+)\}',doc) for k in s.split(',')}
        refs[stem] = cites
        figures = re.findall(r'\\includegraphics\[.*?\]\{(.*?)\}', doc)
        assert len(figures)==4 and all((ROOT/f).is_file() for f in figures)
        if not suffix:
            public.update(figures)
            figures_en[key] = figures
        else:
            assert figures == figures_en[key]
        required = (local_scores + losses + ["43.59", "9.72", "23.11", "4.37", "22.26", "23.17", "4.09", "11.72", "4.04", "14.14"] if key == "main"
                    else corr + [f"{100*audit['omit_third']['weights'][0]:.2f}",
                                 f"{audit['omit_third']['J']['loss_pct']:.2f}",
                                 f"{depth['s40']['restricted'][1]:.3f}", f'{reduced["count"]:,}', str(19105-reduced["count"]), "90.34", "24.99", "27.47", "90.52", "0.706", "0.0061", "9.731", "101.15", "12.19", "22.26"])
        for number in required:
            assert number in doc and number in raw, (stem,number)
        if key=='main':
            abstract = doc.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0]
            assert all(n in abstract for n in ('SEMUCB-WM1','S40RTS','0.41','7.8','1.8','18,746','9.72','9.34','0.14','22','90','30'))
            assert ('地震层析成像表明' if suffix else 'Seismic tomography shows that Earth') in doc
            assert ('同时检出功效' if suffix else 'simultaneous power') in abstract
            assert ('退化' if suffix else 'degeneracy') in abstract
            assert all(n in raw for n in ("15.02", "S8", "S4"))
            assert ('固定最优双站的站址' if suffix else 'at the two optimal sites') in doc
            assert all(x in doc for x in ('70.57','66.20','4.37','S9','96.2','9.14'))
            assert ('通讯作者' if suffix else 'Data and software') in pages[4]
            assert ('第三方' if suffix else 'external inputs') in pages[4]
        else:
            assert all(x in raw for x in ('11.59','70.57','66.20','87.23','S9','S10','2741','303','64.44','34.28','28.60','4.96','15.02'))
            assert r'\label{tab:fixedphysics}' in doc and r'\ref{tab:fixedphysics}' in doc
            cap=doc.split('figS2_ordering_dualsite.pdf}')[1].split(r'\label')[0]
            assert all(name in cap for name in (('地中海','南极','南太平洋','索马里') if suffix else ('Mediterranean','South Pole','South Pacific','Somali')))
        print(stem,len(pages),'pages',len(cites),'references')
    assert refs[key]==refs[key+'_zh']
keys = re.findall(r'(?m)^@\w+\{([^,]+),',(ROOT/'refs.bib').read_text())
assert len(keys)==len(set(keys))
assert direct['main']==direct['main_zh'] and direct['Supplement']==direct['Supplement_zh']
assert direct['main'] | direct['Supplement'] == refs['main'] == set(keys)
print(len(direct['main']), 'direct entries and', len(refs['main']-direct['main']), 'supplement-only')
assert not INTERNAL.search((ROOT/'refs.bib').read_text())
assert 'https://github.com/elphen-wang/deep-earth-neutrino-tomography' in (ROOT/'refs.bib').read_text()
if len(sys.argv)>1:
    with zipfile.ZipFile(sys.argv[1]) as z:
        assert set(z.namelist())==public and len(z.namelist())==len(public)
        for name in public:
            assert z.read(name)==(ROOT/name).read_bytes(), name
    print('English package passed',len(public),'files')
