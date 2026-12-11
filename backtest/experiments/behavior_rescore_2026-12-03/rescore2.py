import sys, os, json, random, math
sys.path.insert(0, os.path.expanduser('~/relic/v4code')); os.chdir(os.path.expanduser('~/relic/v4code'))
from backtest import fit5, fit3, behavior, ds_backend
class A: pass
a = A(); a.state = '/root/relic/fit4'; a.db = '../relic_backtest.db'; a.config = 'config'
a.backend = 'py:backtest.ds_backend:call'; a.m1_scripts = '/mnt/project-files/relic/code/m1/scripts'; a.annotations = None
c = fit5.Ctx5(a)
val = c.cfg['val']
fit3.run_eval(c, 'val_nopersona', val, None)
fit3.run_eval(c, 'val_control', val, None, 'control_generic')
R = {}
for name, tag in [('static40', 'val_static_v3'), ('pack200', 'v5_val_static_200'), ('nopersona', 'val_nopersona'), ('control', 'val_control'),
                  ('null_a', 'val_null_a'), ('null_b', 'val_null_b')]:
    R[name] = behavior.score_arm(c, 'b_' + tag, behavior.pack_samples(c, tag, val))
prev = json.load(open('/root/relic/fit4/behavior_rescore.json'))
off = set()
for name in R:
    pass
# offchat: majority vote across these arms
votes = {}
for r in R.values():
    for k, v in r.items(): votes.setdefault(k, []).append(v['offchat'])
offk = {k for k, v in votes.items() if sum(v) > len(v) / 2}
on = [k for k in val if k not in offk and all(k in r for r in R.values())]
d0 = [R['null_a'][k]['bsim'] - R['null_b'][k]['bsim'] for k in on]
m0 = sum(d0) / len(d0); se = math.sqrt(sum((x - m0) ** 2 for x in d0) / (len(d0) - 1) / len(d0))
def boot(x, y):
    d = [R[y][k]['bsim'] - R[x][k]['bsim'] for k in on]; rng = random.Random(0)
    return round(sum(d) / len(d), 3), sum(1 for _ in range(2000) if sum(rng.choice(d) for _ in d) > 0) / 2000
out = dict(n_inchat=len(on), n_offchat=len(offk & set(val)), noise_se=round(se, 4), null_diff=round(m0, 3),
           mean={k: round(sum(R[k][i]['bsim'] for i in on) / len(on), 3) for k in R},
           static40_vs_nopersona=boot('nopersona', 'static40'), static40_vs_control=boot('control', 'static40'),
           pack200_vs_nopersona=boot('nopersona', 'pack200'), nopersona_vs_control=boot('control', 'nopersona'))
json.dump(out, open('/root/relic/fit4/behavior_rescore2.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1)); print(ds_backend.USAGE)
