import sys, os, json, random
sys.path.insert(0, os.path.expanduser('~/relic/v4code')); os.chdir(os.path.expanduser('~/relic/v4code'))
from backtest import fit5, behavior, ds_backend
class A: pass
a = A(); a.state = '/root/relic/fit4'; a.db = '../relic_backtest.db'; a.config = 'config'
a.backend = 'py:backtest.ds_backend:call'; a.m1_scripts = '/mnt/project-files/relic/code/m1/scripts'; a.annotations = None
c = fit5.Ctx5(a)
val, test = c.cfg['val'], c.cfg['test']
arms = {
 'val': [('打包 40 · 静态小传', 'pack', 'val_static_v3'), ('打包 200', 'pack', 'v5_val_static_200'), ('打包 前一天+当天', 'pack', 'v5_val_static_day'),
         ('打包 40 · 每周小传 v1', 'pack', 'val_r02_cand'), ('打包 40 · 每周小传 v0', 'pack', 'val_null_a'),
         ('多轮 40', 'native', 'v5_val_native_40'), ('多轮 200', 'native', 'v5_val_native_200'), ('多轮 当天', 'native', 'v5_val_native_day'),
         ('多轮 3000', 'native', 'v5_val_native_3000'), ('多轮 12000', 'native', 'v5_val_native_12000')],
 'test': [('打包 40 · 静态小传', 'pack', 'test_static_v3'), ('打包 200', 'pack', 'v5_test_static_200'), ('多轮 12000', 'native', 'v5_test_native_12000'),
          ('不给小传', 'pack', 'test_no_persona'), ('陌生人', 'pack', 'test_control'), ('每周小传 v1', 'pack', 'test_weekly_final'),
          ('每周小传 v1 + 问卷', 'pack', 'test_weekly_final_sr')],
}
R = {}
for split, lst in arms.items():
    ids = val if split == 'val' else test
    for name, kind, tag in lst:
        S = (behavior.pack_samples if kind == 'pack' else behavior.native_samples)(c, tag, ids)
        R[(split, name)] = behavior.score_arm(c, 'b_' + tag, S)
# offchat flag: majority over arms per item
off = {}
for (split, name), r in R.items():
    for k, v in r.items():
        off.setdefault(k, []).append(v['offchat'])
offk = {k for k, v in off.items() if sum(v) > len(v) / 2}
def boot(base, cand, ks):
    d = [cand[k]['bsim'] - base[k]['bsim'] for k in ks if k in base and k in cand]
    rng = random.Random(0)
    return (sum(d) / len(d), sum(1 for _ in range(2000) if sum(rng.choice(d) for _ in d) > 0) / 2000, len(d)) if d else (None, None, 0)
rep = {}
for split in ('val', 'test'):
    ids = val if split == 'val' else test
    base = R[(split, '打包 40 · 静态小传')]
    rows = []
    for name, _, _ in arms[split]:
        r = R[(split, name)]
        allk = [k for k in ids if k in r]; on = [k for k in allk if k not in offk]
        m = lambda ks: round(sum(r[k]['bsim'] for k in ks) / len(ks), 3) if ks else None
        g, p, n = boot(base, r, on)
        inter = [k for k in on if c.ans[k].get('interrupted')]; clean = [k for k in on if not c.ans[k].get('interrupted')]
        rows.append(dict(arm=name, n=len(allk), bsim_all=m(allk), n_inchat=len(on), bsim_inchat=m(on),
                         inchat_vs_base=(round(g, 3) if g is not None else None, p), bsim_clean=m(clean), bsim_interrupted=m(inter)))
    rep[split] = dict(n_offchat=sum(1 for k in ids if k in offk), rows=rows)
from backtest.fit2 import jsave
jsave('/root/relic/fit4/behavior_rescore.json', rep)
for s, v in rep.items():
    print(s, 'offchat items:', v['n_offchat'])
    for r in v['rows']: print('  ', r)
print(ds_backend.USAGE)
