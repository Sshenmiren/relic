import sys, os, json
sys.path.insert(0, os.path.expanduser('~/relic/v4code')); os.chdir(os.path.expanduser('~/relic/v4code'))
from backtest import fit5, ds_backend
class A: pass
a = A(); a.state = '/root/relic/fit4'; a.db = '../relic_backtest.db'; a.config = 'config'
a.backend = 'py:backtest.ds_backend:call'; a.m1_scripts = '/mnt/project-files/relic/code/m1/scripts'; a.annotations = None
c = fit5.Ctx5(a)
model = open('/root/sealed/stage1/psych_model.md').read()
P = '（这份小传是一位心理学者根据你截止 2026-08-19 的聊天写的分析，文中的“她/H”就是你。）\n' + model
c._cached(c._jobs('rp_val_opus200', c.cfg['val'], lambda k: P, 200, 3), 'predictor')
print(ds_backend.USAGE)
