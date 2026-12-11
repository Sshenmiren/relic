import sys, os, json, time
sys.path.insert(0, os.path.expanduser('~/relic/v4code'))
os.chdir(os.path.expanduser('~/relic/v4code'))
from backtest import fit4 as fit, ds_backend
class A: pass
a = A(); a.state = sys.argv[1]; a.db = '../relic_backtest.db'; a.config = 'config'
a.backend = 'py:backtest.ds_backend:call'; a.m1_scripts = '/mnt/project-files/relic/code/m1/scripts'; a.annotations = None
t0 = time.time()
for i in range(4):
    w = fit.cmd_step(a)
    st = json.load(open(os.path.join(a.state, 'config.json')))['stage']
    print('STAGE', st, flush=True)
    if st['name'] == 'done': break
u = dict(ds_backend.USAGE, seconds=round(time.time() - t0))
prev = json.load(open(os.path.join(a.state, 'usage.json'))) if os.path.exists(os.path.join(a.state, 'usage.json')) else []
json.dump(prev + [u], open(os.path.join(a.state, 'usage.json'), 'w'))
print('USAGE', u)
