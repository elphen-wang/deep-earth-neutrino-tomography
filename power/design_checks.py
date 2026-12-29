"""Frozen-design costs, mismatched-template power and the one-plume constraint."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

D = Path(__file__).resolve().parent
C = D.parent / "network/frozen"
K = 9 / 30000
SEM, S40 = [0,1,2,3,4], [5,6,2,3,4]


def read(key):
    return json.loads((C/(key+".json")).read_text())


def evaluate(G, m, truth):
    V = np.linalg.inv(G[:5,:5])
    f = V @ G[:5,truth].sum(1)
    z = f[:2]*np.sqrt(30000*m/V.diagonal()[:2])
    rho = V[0,1]/np.sqrt(V[0,0]*V[1,1])
    def integral(a,b):
        def integrand(t):
            return np.exp(-t*t/2)*ndtr((b-3+rho*t)/np.sqrt(1-rho*rho))/np.sqrt(2*np.pi)
        return quad(integrand,3-a,np.inf,epsabs=1e-12,epsrel=1e-12)[0]
    p = integral(*z)
    assert abs(p-integral(*z[::-1])) < 1e-11
    return dict(fit=f.tolist(), means=z.tolist(), rho=rho, power=p)


def poisson(data, truth, x, M, expected, rng):
    # An independent check in rate space. Fit SEMUCB by weighted QR.
    ok = data["base"]>1e-30
    w = np.array([x,1-x])*30000*M
    base = (w[:,None]*data["base"][ok]).ravel()
    signal = (w[:,None,None]*data["rates"][:,:,ok]).transpose(0,2,1).reshape(-1,7)
    mu = base + signal[:,truth].sum(1)
    assert min(mu)>0
    Q,R = np.linalg.qr(signal[:,:5]/np.sqrt(base[:,None]),mode="reduced")
    inverse = np.linalg.solve(R,Q.T)
    sd = np.linalg.norm(inverse,axis=1)
    linear = inverse/np.sqrt(base)
    means = linear@(mu-base)
    np.testing.assert_allclose(means,expected["fit"],atol=2e-9,rtol=1e-9)
    np.testing.assert_allclose((means/sd)[:2],expected["means"],rtol=1e-10)
    B = (linear[:2]/sd[:2,None]).T
    hits = 0
    for _ in range(100):
        vals = rng.poisson(mu,(100,len(mu)))
        hits += int(((vals-base)@B>3).all(1).sum())
    p = expected["power"]
    assert abs(hits/10000-p) < 5*np.sqrt(p*(1-p)/10000)
    return dict(trials=10000, hits=hits)


def single_constraint(F, coords):
    # A pair and two null fits from the all-nonnegative solution. Check KKT
    # conditions with ONLY Hawaii constrained and bound every other allocation.
    ref = read("constraints")["nonnegative"]
    ids = [coords.index(t) for t in ref["sites"]]
    h = np.einsum("s,sij->ij",ref["weights"],F[ids])
    v = 1-np.asarray(ref["fitted_nulls"])
    assert (v[:,2]<=1+1e-12).all()
    np.testing.assert_allclose(v[[0,1],[0,1]],1.)
    for i,b in enumerate(v):
        g = h@b
        assert abs(g[[1-i,3,4]]).max()<1e-15
        assert g[2]<=1e-15 and abs(g[2]*(1-b[2]))<1e-15
    q = np.einsum("ai,nij,aj->na",v,F,v)
    diff = q[ids[0]]-q[ids[1]]
    lam = -diff[1]/(diff[0]-diff[1])
    assert 0<=lam<=1
    lower = K/(q@np.array([lam,1-lam])).max()
    upper = K/np.diag(v@h@v.T).min()
    assert abs(upper-lower)<1e-9 and abs(upper-ref["upper"])<1e-9
    return dict(lower=lower,upper=upper,lambda_T=lam,gradient_half=(v@h).tolist())


def main():
    grid = np.load(C/"grid.npz")
    coords = grid["coords"].tolist()
    assert len(coords)==19105
    assert len({(a,0 if abs(a)==90 else b) for a,b in coords})==18746
    ref = read("sem")
    ids = [coords.index(t) for t in ref["pair_xy"]]
    x = ref["top"][0]["x"]
    assert ref["top"][0]["sites"] == ref["pair_xy"]
    def fixed(F, design):
        H = x*F[ids[0]] + (1-x)*F[ids[1]]
        m = K*np.linalg.inv(H).diagonal()[:2].max()
        return dict(fixed=m,excess=100*(m/design["network"]["upper_Gt"]-1),
                    optimized=design["pair_upper"],opt_excess=design["excess_pct"])
    fine = np.load(C/"fine.npz")
    np.testing.assert_array_equal(fine["coords"],coords)
    bins = {k:fixed(fine[k],d) for k,d in read("binning").items()}
    assert abs(bins["b12_0"]["fixed"]-ref["pair_upper"])<1e-9
    F = grid["F"]
    cases = {}
    for key,mat in (("s40",F[:,S40][:,:,S40]),("shell",F[:,:8,:8][:,SEM+[7]][:,:,SEM+[7]]),
                    ("smooth",grid["smooth"]),("bands",grid["bands"]),("ring",grid["ring"])):
        d = read(key)
        r = fixed(mat,d)
        r["reallocated"] = read("constraints")[key+"_fixed"]["mass_Gt"]
        r["reallocated_excess"] = 100*(r["reallocated"]/d["network"]["upper_Gt"]-1)
        assert r["fixed"]>=r["reallocated"]-1e-6 and r["reallocated"]>=r["optimized"]-1e-6
        cases[key]=r
    data = np.load(D/"pair_rates.npz")
    np.testing.assert_array_equal(data["coords"],ref["pair_xy"])
    out = dict(bins=bins, variants=cases, hawaii=single_constraint(F[:,:5,:5],coords))
    rng = np.random.default_rng(381305)
    for name in ["nominal","p90"]:
        u = ref["pair"]["p90"] if name=="p90" else ref["top"][0]
        share, mass = u["x"], u["mass_Gt"] if name=="p90" else ref["pair_upper"]
        G = share*F[ids[0]]+(1-share)*F[ids[1]]
        row = dict(share=share,mass=mass)
        for label,truth in [("matched",SEM),("mismatch",S40)]:
            row[label] = evaluate(G,mass,truth)
            row[label].update(poisson(data,truth,share,mass,row[label],rng))
        np.testing.assert_allclose(row["matched"]["power"],.9 if name=="p90" else ref["pair"]["p_at_nominal"],atol=1e-8)
        out[name]=row
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
