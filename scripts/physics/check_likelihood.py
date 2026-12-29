"""Regression tests of the Poisson domain and all eight injection checks on the DGX."""
import json
import numpy as np
import response_studies as rc


def check_domain():
    def one_bin(mu, data):
        return rc.vc8.profile_poisson_lr([np.array([mu])], [np.array([[data-mu]])],
                                         [0], np.ones(1))

    np.testing.assert_allclose(one_bin(1.5, 0.), 3.)
    np.testing.assert_allclose(one_bin(0., 0.), 0.)
    np.testing.assert_allclose(one_bin(2., 1.), 2*(1-np.log(2)))
    for model, data in [(0., 1.), (-1., 1.), (2., -1.)]:
        with np.testing.assert_raises(ValueError):
            one_bin(model, data)
    # For rates (1+x,1+x), the constrained MLE is the average of (0,4).
    fit = {}
    dev = rc.vc8.profile_poisson_lr([np.ones(2)], [np.array([[-1., 3.], [1., 1.]])],
                                    [0], np.array([1., 0.]), diagnostics=fit)
    np.testing.assert_allclose(dev, 8*np.log(2))
    assert fit['converged']


def main():
    check_domain()
    grid = rc.geo.ExactGPUGrid(rc.sem_dep, rc.sem_lat, rc.sem_lon, rc.sem_tmpl[:5])
    # The two South Pole samples share coordinates but have distinct flux and response.
    base, dp = rc.run_prop_180(rc.FAC7_LATS, rc.FAC7_LONS, grid)
    rc.EXP_CFG['DeepCore'] = dict(mass=10., eff=.6, eth=5., sigE={'e':.25, 'mu':.25},
                                  sigZ=15., cid=False)
    rc.flux_fac7['DeepCore'] = rc.vc8.interp_flux_180(rc.scan.load_flux('IceCube-DeepCore'), rc.E_FLAT)
    names = list(rc.FAC7_NAMES)
    rc.FAC7_NAMES.append('DeepCore')
    dp = np.concatenate([dp, dp[[names.index('Upgrade')]]])
    results = {}
    try:
        for i, name in enumerate(rc.FAC7_NAMES):
            row = {}
            for k, label in enumerate(['tuzo', 'jason']):
                vals = []
                for truth in (np.eye(5)[k], np.ones(5)):
                    stats = {}
                    value = rc.eval_poisson_lr_fac7(base, dp, test_idx=(k,), f_true=truth,
                                                    fac_indices=[i], diagnostics=stats)
                    vals.append(dict(stat=value, **stats))
                row[label] = dict(single=vals[0], all_five=vals[1],
                                  relative=abs(vals[0]['stat']/vals[1]['stat']-1))
            results[name] = row
            print(name, row['tuzo']['relative'], row['jason']['relative'])
    finally:
        rc.FAC7_NAMES[:] = names
        del rc.EXP_CFG['DeepCore'], rc.flux_fac7['DeepCore']
    (rc.OUT_DIR/'likelihood_checks.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
