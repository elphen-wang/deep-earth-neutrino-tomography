"""Independent Cartesian migration test and calibration at the constrained optimum."""
from pathlib import Path
import sys, json
import numpy as np
from scipy.stats import qmc

D = Path(__file__).resolve().parent
A = D.parent / "network"
sys.path.insert(0, str(A))
from response import response, expand
from experiment import boundary

cz = np.array([[-.999, -.84, -.55, -.01, 0.]])
seed, power = 734248, 15
r = expand(response(cz, power=power, seed=seed))
u, v = qmc.Sobol(2, scramble=True, seed=seed).random_base2(power).T
t = np.deg2rad(5.) * np.sqrt(-2*np.log1p(-u))
rays = np.array([np.cos(t),np.sin(t)*np.cos(2*np.pi*v),np.sin(t)*np.sin(2*np.pi*v)])
for k,c in enumerate(cz[0]):
    s = np.sqrt(1-c*c)
    for i in range(12):
        for j in (0,7,15):
            p = (i+(j+.5)/16)*np.pi/6
            a,b = np.cos(p),np.sin(p)
            x,y,z = np.array([[s*a,c*a,-b],[s*b,c*b,a],[c,-s,0]]) @ rays
            np.testing.assert_allclose(x*x+y*y+z*z,1,atol=2e-15,rtol=0)
            h = np.histogram2d(-z, np.arctan2(y,x)%(2*np.pi), bins=(10,12),
                               range=((0,1),(0,2*np.pi)))[0]
            np.testing.assert_array_equal(h/len(t),r[0,k,i,j])
horizon = r[0,-1,0,0].sum()
assert abs(horizon-.5)<.001
old = np.load(A/"comparison/step20.npz")
new = np.load(D/"lowcut.npz")
np.testing.assert_array_equal(old["coords"],new["coords"])
diag = np.sqrt(old["F"].diagonal(axis1=1,axis2=2))
err = np.max(np.abs(new["F"]-old["F"])/diag[:,:,None]/diag[:,None,:])
assert err < 2.35e-6
m = json.loads((A/"frozen/constraints.json").read_text())["nonnegative"]
g = np.load(A/"frozen/grid.npz")
ids = [g["coords"].tolist().index(x) for x in m["sites"]]
F = 30000*m["upper"]*np.einsum("n,nij->ij",m["weights"],g["F"][ids,:5,:5])
rng = np.random.default_rng(54132)
print(json.dumps(dict(directions=180,horizon=horizon,normalized_change=err,
                      nonnegative=boundary(rng,F,False),box=boundary(rng,F,True)),indent=2))
