"""Profile a local null in the positive linear rate model."""
import numpy as np

def fit(R,test):
    y = R.sum(0)
    cols = np.delete(R[1:],test,axis=0)
    assert y.min()>0
    q = np.ones(4)
    for step in range(50):
        mu = R[0]+q@cols
        assert mu.min()>0.
        grad = cols@((mu-y)/mu)
        hess = (cols*(y/mu**2))@cols.T
        shift = np.linalg.solve(hess,grad)
        if max(abs(shift))<1.e-9:
            break
        q -= shift
    else:
        raise ArithmeticError("Newton solver failed")
    z = (mu-y)/y
    dev = 2*np.sum(y*(z-np.log1p(z)))
    return dict(mass_Gt=9/(30000*dev),null_fit=np.insert(q,test,0.).tolist(),
                max_abs_grad=abs(grad).max(),max_rate_difference=abs(z).max())
