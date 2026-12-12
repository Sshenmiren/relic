import sys, os, json, random
sys.path.insert(0, os.path.expanduser('~/relic/v4code')); os.chdir(os.path.expanduser('~/relic/v4code'))
from backtest import fit5, fit4, fit3, native, ds_backend
from backtest.fit2 import paired_gain, objective
class A: pass
a = A(); a.state = '/root/relic/fit4'; a.db = '../relic_backtest.db'; a.config = 'config'
a.backend = 'py:backtest.ds_backend:call'; a.m1_scripts = '/mnt/project-files/relic/code/m1/scripts'; a.annotations = None
c = fit5.Ctx5(a)
v3 = json.load(open('/root/relic/fit4/persona_v3static.json')); static = lambda k: v3['text']
val, test = c.cfg['val'], c.cfg['test']
R = {}
R['pack_40'], _ = fit3.run_eval(c, 'val_static_v3', val, v3)
for m in ('200', 'day'):
    R[f'pack_{m}'] = c.eval_arm(f'v5_val_static_{m}', val, static, m, ns=3)
S = {}
for n in (40, 200, 'day', 3000, 12000):
    R[f'native_{n}'], S[n] = native.run_arm(c, f'v5_val_native_{n}', val, 40 if n == 'day' else n, static)
def simgain(x, y):
    ks = [k for k in R[x] if k in R[y]]; d = [R[y][k]['sim'] - R[x][k]['sim'] for k in ks]
    rng = random.Random(0); w = sum(1 for _ in range(2000) if sum(rng.choice(d) for _ in d) > 0) / 2000
    return round(sum(d) / len(d), 3), w, len(d)
rep = {k: dict(fit4.summ(c, r), clean=fit4.summ(c, r, False), interrupted=fit4.summ(c, r, True)) for k, r in R.items()}
for x in R:
    if x != 'pack_40':
        g, pw, n = paired_gain(R['pack_40'], R[x]); rep[f'{x}_vs_pack_40'] = dict(J_gain=g, p=pw, n=n, sim=simgain('pack_40', x))
rep['native_12000_vs_pack_200'] = dict(sim=simgain('pack_200', 'native_12000'), J=paired_gain(R['pack_200'], R['native_12000'])[:2])
# test once: pack_200 and native_12000 vs pack_40
T = {'pack_40': fit3.run_eval(c, 'test_static_v3', test, v3)[0]}
c.eval_arm('v5_test_static_200', test, static, '200', ns=1)
T['pack_200'] = c.eval_arm('v5_test_static_200', test, static, '200', ns=3)
T['native_12000'], ST = native.run_arm(c, 'v5_test_native_12000', test, 12000, static)
rep['test'] = {k: dict(fit4.summ(c, r), clean=fit4.summ(c, r, False), interrupted=fit4.summ(c, r, True)) for k, r in T.items()}
for x in ('pack_200', 'native_12000'):
    g, pw, n = paired_gain(T['pack_40'], T[x])
    ks = [k for k in T[x] if k in T['pack_40']]; d = [T[x][k]['sim'] - T['pack_40'][k]['sim'] for k in ks]
    rep['test'][f'{x}_vs_pack_40'] = dict(J_gain=g, p=pw, n=n, sim_gain=sum(d) / len(d))
json.dump(dict(rep=rep, usage=dict(native=dict(native.USAGE), pack=dict(ds_backend.USAGE))), open('/root/relic/fit4/v5_final.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(rep, ensure_ascii=False, indent=1)); print(native.USAGE, ds_backend.USAGE)
