import sys, os, json
sys.path.insert(0, os.path.expanduser('~/relic/code')); os.chdir(os.path.expanduser('~/relic/code'))
from backtest import fit3, fit2, ds_backend
class A: pass
a = A(); a.state = '/root/relic/fit3'; a.db = '../relic_backtest.db'; a.config = 'config'
a.backend = 'py:backtest.ds_backend:call'; a.m1_scripts = '/mnt/project-files/relic/code/m1/scripts'
c = fit3.Ctx3(a)
empty = dict(version=-1, text='（这里没有小传。只根据下面的材料，按你自己的样子回。）', built_until=0)
v0 = json.load(open('/root/relic/fit3/persona_v0.json'))
base, _ = fit3.run_eval(c, 'val_null_a', c.cfg['val'], v0)
nop, _ = fit3.run_eval(c, 'val_nopersona', c.cfg['val'], None)
rows, _ = fit3.run_eval(c, 'val_roleplay_empty', c.cfg['val'], empty)
out = {}
for name, (x, y) in {'roleplay_empty_vs_nopersona': (nop, rows), 'v0_vs_roleplay_empty': (rows, base)}.items():
    g, p, n = fit2.paired_gain(x, y); out[name] = dict(gain=g, p_improve=p, n=n)
n = len(rows); ll = [x['ll'] for x in rows.values() if x['ll'] is not None]
out['roleplay_empty'] = dict(J=fit2.objective(rows), sim=sum(x['sim'] for x in rows.values())/n, ll=sum(ll)/len(ll), p_reply=sum(x['p_reply'] for x in rows.values())/n, tier_hit=sum(x['pred_tier']==x['real'] for x in rows.values())/n)
out['usage'] = ds_backend.USAGE
json.dump(out, open('/root/relic/fit3/ablation_roleplay.json', 'w'), ensure_ascii=False, indent=1); print(json.dumps(out, ensure_ascii=False, indent=1))
