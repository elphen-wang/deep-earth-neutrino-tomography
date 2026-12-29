"""Validate fine binning and fit every registered azimuth definition on the same ocean grid."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
from design import D,sites,optimize

if __name__=='__main__':
    root=Path(sys.argv[1])
    data=np.load(root/'fine.npz')
    np.testing.assert_array_equal(data['coords'],sites)
    out={}
    for k in data:
        if k=='coords': continue
        v=optimize(data[k],sites)
        out[k]=v
        print(k,v['single'],v['pair_upper'],v['network']['upper_Gt'],v['excess_pct'],v['pair_xy'],v['network']['sites'],flush=True)
    (root/'binning.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
