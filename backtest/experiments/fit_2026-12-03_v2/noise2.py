import sys, os, json, time
sys.path.insert(0, os.path.expanduser('~/relic/code')); os.chdir(os.path.expanduser('~/relic/code'))
from backtest import fit2, ds_backend
class A: pass
a = A(); a.state = sys.argv[1]; a.db = '../relic_backtest.db'; a.config = 'config'
a.backend = 'py:backtest.ds_backend:call'; a.m1_scripts = '/mnt/project-files/relic/code/m1/scripts'
c = fit2.Ctx(a); t0 = time.time()
ra = fit2.run_eval(c, 'val_null_a', c.cfg['val'], [])
rb = fit2.run_eval(c, 'val_null_b', c.cfg['val'], [])
g, pw, n = fit2.paired_gain(ra, rb)
out = dict(temp=os.environ.get('DS_PRED_TEMP'), null_gain=g, null_p=pw, se=fit2.null_se(ra, rb), n=n, J_a=fit2.objective(ra), J_b=fit2.objective(rb),
           sim_a=sum(r['sim'] for r in ra.values())/len(ra), discrim_a=sum(r['discrim'] for r in ra.values())/len(ra),
           usage=dict(ds_backend.USAGE), seconds=round(time.time()-t0))
json.dump(out, open(os.path.join(a.state, 'noise_temp.json'), 'w'), indent=1); print(out)
