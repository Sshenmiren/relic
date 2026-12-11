import sys, os, json, random, math, collections
sys.path.insert(0, os.path.expanduser('~/relic/v4code')); os.chdir(os.path.expanduser('~/relic/v4code'))
from backtest import fit5, behavior, ds_backend
class A: pass
a = A(); a.state = '/root/relic/fit4'; a.db = '../relic_backtest.db'; a.config = 'config'
a.backend = 'py:backtest.ds_backend:call'; a.m1_scripts = '/mnt/project-files/relic/code/m1/scripts'; a.annotations = None
c = fit5.Ctx5(a)
val = c.cfg['val']
arms = [('打包200·静态小传', 'pack', 'v5_val_static_200'), ('打包40·静态小传', 'pack', 'val_static_v3'), ('不给小传', 'pack', 'val_nopersona'),
        ('陌生人', 'pack', 'val_control'), ('多轮200·静态小传', 'native', 'v5_val_native_200'),
        ('多轮200·Opus模型+思考', 'native', 'hy_val_native200_opus'), ('打包200·Opus模型', 'pack', 'or_val_opus200'), ('打包200·Opus模型·代入', 'pack', 'rp_val_opus200')]
R = {}
for name, kind, tag in arms:
    S = (behavior.pack_samples if kind == 'pack' else behavior.native_samples)(c, tag, val)
    R[name] = behavior.score_arm(c, 'b_' + tag, S)
votes = collections.defaultdict(list)
for r in R.values():
    for k, v in r.items(): votes[k].append(v['offchat'])
offk = {k for k, v in votes.items() if sum(v) > len(v) / 2}
on = [k for k in val if k not in offk and all(k in r for r in R.values())]
dev = [k for k in on if c.labels.get(k) in ('none', 'cold', 'deflect', 'alt')]
def mean(n, ks): return round(sum(R[n][k]['bsim'] for k in ks) / len(ks), 3)
def boot(x, y, ks):
    d = [R[y][k]['bsim'] - R[x][k]['bsim'] for k in ks]; rng = random.Random(0)
    return round(sum(d) / len(d), 3), sum(1 for _ in range(2000) if sum(rng.choice(d) for _ in d) > 0) / 2000
out = dict(n_inchat=len(on), n_dev=len(dev), dev_labels=dict(collections.Counter(c.labels.get(k) for k in dev)),
           all={n: mean(n, on) for n in R}, deviant={n: mean(n, dev) for n in R},
           cmp={f'{y} vs {x}': dict(all=boot(x, y, on), dev=boot(x, y, dev)) for x, y in [
               ('多轮200·静态小传', '多轮200·Opus模型+思考'), ('打包200·静态小传', '打包200·Opus模型'),
               ('打包200·静态小传', '多轮200·Opus模型+思考'), ('不给小传', '打包200·Opus模型'), ('陌生人', '打包200·Opus模型'), ('打包200·静态小传', '打包200·Opus模型·代入'), ('打包200·Opus模型', '打包200·Opus模型·代入')]})
json.dump(out, open('/root/relic/fit4/opus_score.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1)); print(ds_backend.USAGE)
