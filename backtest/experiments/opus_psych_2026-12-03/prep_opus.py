import sys, os, json, random, datetime as dt
sys.path.insert(0, os.path.expanduser('~/relic/v4code')); os.chdir(os.path.expanduser('~/relic/v4code'))
from backtest import fit5, behavior, packer
from backtest.fit5 import FORB
class A: pass
a = A(); a.state = '/root/relic/fit4'; a.db = '../relic_backtest.db'; a.config = 'config'
a.backend = 'py:backtest.ds_backend:call'; a.m1_scripts = '/mnt/project-files/relic/code/m1/scripts'; a.annotations = None
c = fit5.Ctx5(a)
val = c.cfg['val']
# offchat majority over the two cached val pack arms
votes = {}
for tag in ('val_static_v3', 'v5_val_static_200'):
    r = behavior.score_arm(c, 'b_' + tag, behavior.pack_samples(c, tag, val))
    for k, v in r.items(): votes.setdefault(k, []).append(v['offchat'])
inchat = [k for k in val if k in votes and sum(votes[k]) < len(votes[k]) / 2 + 0.01 and not all(votes[k])]
inchat = [k for k in val if k in votes and not any(votes[k])] if len(inchat) > 80 else inchat
rng = random.Random(7); pick = sorted(rng.sample(inchat, 30), key=lambda k: c.items[k].T)
W = min(c.items[k].T for k in val)
root = '/root/sealed'; os.makedirs(root, exist_ok=True)
tz_h = c.d.people['persons']['H']['tz']
hist = [m for m in packer.history(c.d, W) if m.kind != 'system' and m.ts < W]
out, prev = [], None
for m in hist:
    if prev is not None and m.ts - prev >= 3600:
        out.append(f"—— 中间 {(m.ts - prev)/3600:.1f} 小时没有消息 ——")
    out.append(packer._line(m, tz_h, c.d.tz_profile('P').tz_at(m.ts))); prev = m.ts
assert all(m.ts < W for m in hist)
kb = c.kb.snapshot(W)
kbt = '\n'.join(f"- {cl.text}（置信 {cl.confidence}）" for cl in kb if cl.known_at <= W and cl.status != 'pending' and (cl.valid_to is None or cl.valid_to > W))
os.makedirs(f'{root}/stage1', exist_ok=True)
open(f'{root}/stage1/chat_before_cutoff.txt', 'w').write('\n'.join(out))
open(f'{root}/stage1/kb_at_cutoff.txt', 'w').write(kbt)
for f in FORB:
    pass
meta = dict(W=W, W_local=packer.fmt_local(W, tz_h), n_msgs=len(hist), chars=sum(len(x) for x in out), items=pick)
for k in pick:
    it = c.items[k]
    text, mt = packer.build(c.d, c.kb, it, 'full', rules=[], recent_n=200)
    packer.assert_point_in_time(mt, text, FORB)
    os.makedirs(f'{root}/items/{k}', exist_ok=True)
    open(f'{root}/items/{k}/packet.txt', 'w').write(text)
json.dump(meta, open(f'{root}/meta.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in meta.items() if k != 'items'}, ensure_ascii=False), len(inchat))
