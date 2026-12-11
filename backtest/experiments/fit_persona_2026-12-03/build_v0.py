import sys, os, json
sys.path.insert(0, os.path.expanduser('~/relic/code')); os.chdir(os.path.expanduser('~/relic/code'))
from backtest import fit3, fit2, ds_backend
class A: pass
a = A(); a.state = '/root/relic/fit3'; a.db = '../relic_backtest.db'; a.config = 'config'
a.backend = 'py:backtest.ds_backend:call'; a.m1_scripts = '/mnt/project-files/relic/code/m1/scripts'
c = fit3.Ctx3(a)
prompt, until = fit3.build_v0(c, c.cfg['c0'])
print('prompt chars', len(prompt))
res = c._cached({'build__v0': prompt}, 'optimizer')
print(res['build__v0']); print(len(res['build__v0'])); print(ds_backend.USAGE)
