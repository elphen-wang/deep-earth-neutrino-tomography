"""Check labelled article claims against numerical sources without compiling TeX."""
from pathlib import Path
import json, math, re

D=Path(__file__).resolve().parent
P=D.parents[1]
A=D.parent/"network"
def get(stem, folder=A/"frozen"):
    return json.loads((folder/(stem+".json")).read_text())

def only(text,tag):
    rows=[s for s in text.splitlines() if tag in s]
    assert len(rows)==1, (tag,len(rows))
    return rows[0]

def values(d,digits):
    return [f"{t:.{digits}f}" for t in (d["single"],d["pair_upper"],d["network"]["upper_Gt"])]

def stress_row(d):
    """Compute the last four columns from the full-precision allocation certificate."""
    h = d["network"]
    m1, m2, optimum = d["single"], d["pair_upper"], h["upper_Gt"]
    v = h["template_vectors"]
    # The simple quadrant probability applies only when BOTH means equal 3.
    assert all(math.isclose(m, optimum, rel_tol=1.e-9) for m in h["marginal_Gt"])
    rho = v[0][1] / math.sqrt(v[0][0] * v[1][1])
    saving = 100 * (1 - m2/m1)
    excess = 100 * (m2/optimum - 1)
    power = 25 + 50 * math.asin(rho)/math.pi
    assert 0 <= excess < 5 and abs(excess - d["excess_pct"]) < 1.e-7
    assert all(w > 0 for w in h["weights"])
    return [f"{val:.2f}" for val in (saving, excess, power)] + [str(len(h["sites"]))]


def check_scope(m, s, zh):
    """Guard meaning where identical numbers can describe different tests."""
    tests = [
        (m, "DeepCore", "七设施合计中" if zh else "seven-facility sum"),
        (m, "15.02", "S40RTS 的站网下界" if zh else "S40RTS network minimum"),
        (s, "3.6"+r"\times10^{-5}", "单设施逐省检验" if zh else "Single-facility tests of one province"),
        (s, "3.6"+r"\times10^{-5}", "七设施合并" if zh else "seven-facility five-template"),
        (s, "IceCube", "分别分箱，联合拟合" if zh else "joint fit in separate bins"),
        (s, "1.24"+r"\%", "逐能量归一化" if zh else "energy-dependent normalization"),
        (s, "1.246"+r"\times", "65" if zh else "65 values"),
        (s, "0.001354", "复合零假设" if zh else "composite null"),
    ]
    for doc, mark, meaning in tests:
        assert any(mark in line and meaning in line for line in doc.splitlines()), (mark, meaning)
    for doc in (m, s):
        assert ("固定阈值" if zh else "fixed thresholds") in only(doc, "4.37 ")
    assert r"V G_{IJ}f^{\rm true}" in s


ref=get("sem")
bins=get("binning")
r=get("results",D)
assert ref["top"][0]["sites"]==[[10,53],[-58,-171]]
assert ref["single_xy"]==[-44,110]
assert get("diagnostics")["joint"][0]["xy"]==[9,52]
for zh in (False,True):
    suffix="_zh" if zh else ""
    m,s=[(P/(f+suffix+".tex")).read_text() for f in ("main","Supplement")]
    check_scope(m, s, zh)
    abstract=m.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0].strip()
    assert "30" in abstract and "0.49" in abstract
    assert zh or len(abstract)<=600
    assert r"\includegraphics[width=.96\textwidth]{figs/figS4_design.pdf}" in s
    assert ("逐射线球面角迁移" if zh else "Ray-by-ray spherical migration") in s
    assert "20,000" in only(s,"6017.6")
    names=("单站","双站","站网") if zh else ("Single","Pair","Network")
    row=only(m,r"\multicolumn{5}{l}{"+names[0])
    assert row.endswith(r"\quad ".join(f"{k} {v}~Gt " for k,v in zip(names,values(ref,2))).rstrip()+r"}\\")
    assert "SP-58S" in only(m, "41.8"+r"\%") and "53" in only(m,"41.8"+r"\%")
    assert "NP-24N" in only(m,"76.8~Gt") and "162" in only(m,"76.8")
    assert f"{r['p90']['mismatch']['power']*100:.2f}" in only(m,"4.37")
    labels=["基准","S40RTS","逐深度扣均值","球壳","球壳加 7 模式","球壳加 37 模式","扣环均值","水深上限 4450 m","水深上限 4000 m"] if zh else ["Reference","S40RTS","Depth centering","Shell","Shell + 7 modes","Shell + 37 modes","Ring subtraction","Depth cap 4450 m","Depth cap 4000 m"]
    stress = [ref, get("s40"), get("lateral",A)["fit"]]
    stress.extend(get(key) for key in ("shell","smooth","bands","ring","depth4450","depth4000"))
    assert "15.02" in m and "S8" in m and "S4" in m
    assert "303" in s and "2741" in s and "287" in s
    assert ("逐射线" if zh else "ray-resolved") in abstract
    assert ("名义" if zh else "nominal") in abstract
    assert ("示例站点" if zh else "representative Swedish site") in s
    assert f"{r['variants']['s40']['excess']:.2f}" in only(m,"15.02")
    for tab,models,prec in [
        ("opt", [("逐射线（未细分）" if zh else "Ray, unsplit",get("sem",A/"comparison"))]+[(str(n),bins[f"b{n}_0"]) for n in (12,24,48)],3),
        ("raystress",list(zip(labels,stress,strict=True)),2)]:
        block=s.split(r"\label{tab:"+tab+"}")[1].split(r"\end{tabular}")[0]
        for key,d in models:
            fields=[key]+values(d,prec)
            if prec==3: fields.append(f"${d['excess_pct']:.2f}"+r"\%$")
            if tab == "raystress": fields.extend(stress_row(d))
            assert " & ".join(fields)+r"\\" in block,(tab,fields)
    fixed=only(s,"10.238~Gt")
    for key in ("fixed","reallocated","optimized"):
        assert f"{r['variants']['s40'][key]:.3f}~Gt" in fixed
    for key in ("excess","opt_excess"):
        nums=[o[key] for o in r["bins"].values()]
        for q in (min(nums),max(nums)): assert f"{q:.2f}" in fixed
    paired=get("paired",D)
    p90=paired["p90"]["rows"]
    change=100*(p90["S40/S40"]["power"] - p90["S40/SEM"]["power"])
    assert all(f"{change:.2f}" in text for text in (m,s))
    for tail in p90["S40/SEM"]["local_null_tails"]:
        assert f"{tail:.6f}" in s
    s40=r["variants"]["s40"]
    gap=100*(s40["fixed"]/get("s40")["network"]["upper_Gt"]-1)
    assert math.isclose(gap,s40["excess"],abs_tol=1.e-7)
    assert f"{gap:.2f}" in fixed
    assert "0.843" in only(s,"0.836")
    table=s.split(r"\label{tab:paired}")[1].split(r"\end{tabular*}")[0]
    for code in ("SEM/SEM","SEM/S40","S40/S40","S40/SEM"):
        fields=code.split("/")
        for name in ("nominal","p90"):
            row=paired[name]["rows"][code]
            fields.append(f"{row['power']*100:.2f} ({row['hits']*100/row['trials']:.2f})")
            if code in ("SEM/SEM","S40/SEM"):
                old=r[name]["matched" if code=="SEM/SEM" else "mismatch"]
                assert abs(row["power"]-old["power"])<1.e-10
        assert " & ".join(fields)+r"\\" in table,fields
    for case in paired["hawaii"]:
        assert f"{case['tail']:.6f}" in s
    assert f"{r['hawaii']['upper']:.3f}~Gt" in only(s,"0.45994")
    for kind in ("nonnegative","box"):
        for t in get("controls",D)[kind]:
            assert f"{t['tail_at_9']:.5f}" in only(s,"0.00290")
    assert all(x in only(s,"0.01157") for x in ("0.01029","0.01107","0.00948"))
print("Core bilingual response, station, mass, sign, power and constraint checks passed")
