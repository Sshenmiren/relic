import sys, os, json, time
sys.path.insert(0, os.path.expanduser('~/relic/v4code')); os.chdir(os.path.expanduser('~/relic/v4code'))
from backtest import fit5, fit4, fit3, native, ds_backend
from backtest.fit2 import paired_gain, objective
class A: pass
a = A(); a.state = '/root/relic/fit4'; a.db = '../relic_backtest.db'; a.config = 'config'
a.backend = 'py:backtest.ds_backend:call'; a.m1_scripts = '/mnt/project-files/relic/code/m1/scripts'; a.annotations = None
c = fit5.Ctx5(a)
v3 = json.load(open('/root/relic/fit4/persona_v3static.json')); static = lambda k: v3['text']
val, test = c.cfg['val'], c.cfg['test']
rows, t0 = {}, time.time()
def cost():
    m = native.USAGE['miss'] + 0; h = native.USAGE['hit']
    return dict(native=dict(native.USAGE), pack=dict(ds_backend.USAGE))
rows['pack_40'], _ = fit3.run_eval(c, 'val_static_v3', val, v3)
for mode in ('200', 'day'):
    c.eval_arm(f'v5_val_static_{mode}', val, static, mode, ns=1)
    rows[f'pack_{mode}'] = c.eval_arm(f'v5_val_static_{mode}', val, static, mode, ns=3)
    print(mode, fit4.summ(c, rows[f'pack_{mode}']), cost(), flush=True)
for n in (40, 200, 'day', 3000, 12000):
    if n == 'day':
        import collections
        # per-item day window -> run item by item through n_msgs computed per item
        rs = {}
        nm = {k: fit5.recent_n_for(c, c.items[k], 'day') for k in val}
        groups = collections.defaultdict(list)
        for k in val: groups[nm[k]].append(k)
        allrows, allsamples = {}, {}
        for nn, ks in groups.items():
            r, s = native.run_arm(c, 'v5_val_native_day', ks, nn, static)
            allrows.update(r); allsamples.update(s)
        rows['native_day'] = allrows
    else:
        rows[f'native_{n}'], _ = native.run_arm(c, f'v5_val_native_{n}', val, n, static)
    print(n, fit4.summ(c, rows[f'native_{n}']), cost(), flush=True)
rep = {k: dict(fit4.summ(c, r), clean=fit4.summ(c, r, False), interrupted=fit4.summ(c, r, True)) for k, r in rows.items()}
for x in rows:
    if x != 'pack_40':
        g, pw, n = paired_gain(rows['pack_40'], rows[x]); rep[f'{x}_vs_pack_40'] = dict(gain=g, p_improve=pw, n=n)
json.dump(dict(rep=rep, usage=cost(), seconds=time.time() - t0), open('/root/relic/fit4/v5_val.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(rep, ensure_ascii=False, indent=1))
