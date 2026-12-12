import sys, os, json
sys.path.insert(0, os.path.expanduser('~/relic/code')); os.chdir(os.path.expanduser('~/relic/code'))
from backtest import fit, ds_backend
class A: pass
a = A(); a.state = '/root/relic/fit'; a.db = '../relic_backtest.db'; a.config = 'config'
a.backend = 'py:backtest.ds_backend:call'; a.m1_scripts = '/mnt/project-files/relic/code/m1/scripts'
c = fit.Ctx(a)
base = json.load(open('/root/relic/fit/val_current.json'))
out = {}
for rep in (1, 2, 3):
    tag = f'noise_val_rep{rep}'
    p, _ = c.predict(tag, c.cfg['val'], [])
    j, _ = c.judge(tag, p)
    rows = c.item_scores(p, j)
    g, pw, n = fit.paired_gain(base, rows, seed=rep)
    out[tag] = dict(J=fit.objective(rows), gain_vs_r00=g, p_improve=pw, n=n)
    print(tag, out[tag], flush=True)
json.dump(out, open('/root/relic/fit/noise_floor.json', 'w'), indent=1)
print('USAGE', ds_backend.USAGE)
