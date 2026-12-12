"""Fitting loop: cut -> predict -> compare with the real reply -> revise the rule card -> repeat, without overfitting.

What gets revised: a small card of general rules about her ("经验规则"), injected into every packet.
Nothing else in the packet is hand-edited per message.

Anti-overfitting design
  - time split of items: train (earliest 60%) / validation (next 20%) / test (last 20%).
    The optimizer only ever sees train items. Validation decides accept/reject. Test is run ONCE at the end.
  - every round uses a FRESH random batch of train items, so rules must hold beyond one fixed set.
  - each rule carries learned_until = the latest reply time among its evidence; a packet at T only shows
    rules with learned_until <= T (no rule can carry the future into an earlier cut).
  - edits are script-checked: <= MAX_EDITS per round, <= MAX_RULES total, <= 80 chars, >= 3 evidence items
    from >= 2 different days, and no rare phrase copied from an evidence reply (common catchphrases allowed).
  - a candidate card is accepted only if it beats the current card on validation (paired bootstrap,
    P(improvement) >= ACCEPT_P and mean gain >= MIN_GAIN). Otherwise it is rolled back. All attempts are logged.
  - the control group (generic person, no data about her) and the no-rules card are re-run on test.

Usage (each `step` advances as far as finished model outputs allow; safe to re-run):
  python -m backtest.fit init  --db DB --config CFG --state DIR [--claims claims.jsonl] [--train-batch 20 --n-val 20 --n-test 20 --rounds 5]
  python -m backtest.fit step  --db DB --config CFG --state DIR --backend queue|fake|py:module:func
  python -m backtest.fit status --state DIR
With the queue backend, prompts appear in DIR/queue/todo/*.txt (role in the file name); write each reply to
DIR/queue/done/<same id>.json and call step again.
"""
import argparse, json, os, random, math, collections, re, datetime as dt
from .data import load, fmt_local, SKIP
from .items import build_items, BUCKETS
from .kb import StubKB
from . import packer, prompts, backends
from .run import iid, item_cls, FORBIDDEN, norm, TIER_ORDER, load_pred

MAX_EDITS, MAX_RULES = 3, 15
ACCEPT_P, MIN_GAIN = 0.8, 0.01
LL_W = 0.15
JUDGE_BATCH = 6


# ---------------- state ----------------
def P(state, *a):
    return os.path.join(state, *a)


def jload(path, default=None):
    return json.load(open(path, encoding='utf-8')) if os.path.exists(path) else default


def jsave(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def log(state, rec):
    rec['at'] = dt.datetime.now(dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')
    open(P(state, 'history.jsonl'), 'a', encoding='utf-8').write(json.dumps(rec, ensure_ascii=False) + '\n')


def cmd_init(a):
    d = load(a.db, a.config)
    items = [i for i in build_items(d) if i.T >= d.msgs[0].ts + 14 * 86400]
    items.sort(key=lambda i: i.T)
    n = len(items)
    c1, c2 = items[int(n * .6)].T, items[int(n * .8)].T
    tz = d.people['persons']['H']['tz']
    rng = random.Random(a.seed)
    split = {'train': [], 'val': [], 'test': []}
    for it in items:
        it.cls = item_cls(d, it)
        split['train' if it.T < c1 else 'val' if it.T < c2 else 'test'].append(it)

    def strat(pool, k):
        # over-weight the rare non-hot / slow cases so rapid-fire chat does not drown everything
        hot = [i for i in pool if i.cls == 'hot' and i.bucket < 2]
        oth = [i for i in pool if not (i.cls == 'hot' and i.bucket < 2)]
        k2 = min(len(oth), k // 2)
        return rng.sample(oth, k2) + rng.sample(hot, min(len(hot), k - k2))
    val, test = strat(split['val'], a.n_val), strat(split['test'], a.n_test)
    answers = {}
    for it in split['train'] + val + test:
        ctx = [m for m in packer.history(d, it.T) if m.kind != 'system'][-8:]
        answers[iid(it)] = dict(T=it.T, T_local=fmt_local(it.T, tz), cls=it.cls, bucket=it.bucket, wall_s=it.wall_s,
                                reply_ts=it.reply_ts, reply=[m.text or f'[{m.kind}]' for m in it.reply_msgs],
                                reply_ids=[m.id for m in it.reply_msgs],
                                p_last=[m.text for m in it.p_turn][-3:],
                                context=[f"{'她' if m.p == 'H' else 'P'}: {(m.text or '[' + m.kind + ']')[:200]}" for m in ctx])
    cfg = dict(cuts=[c1, c2], cuts_local=[fmt_local(c1, tz), fmt_local(c2, tz)],
               train=[iid(i) for i in split['train']], val=[iid(i) for i in val], test=[iid(i) for i in test],
               train_batch=a.train_batch, rounds=a.rounds, claims=a.claims, seed=a.seed,
               stage={'round': 0, 'name': 'baseline_val'})
    jsave(P(a.state, 'config.json'), cfg)
    jsave(P(a.state, 'answers.json'), answers)
    jsave(P(a.state, 'rules.json'), [])
    log(a.state, {'event': 'init', 'n_train_pool': len(cfg['train']), 'n_val': len(val), 'n_test': len(test), 'cuts': cfg['cuts_local']})
    print(f"train pool {len(cfg['train'])}, val {len(val)}, test {len(test)}; cuts {cfg['cuts_local']}")


# ---------------- predict / judge helpers ----------------
class Ctx:
    def __init__(self, a):
        self.a = a
        self.state = a.state
        self.cfg = jload(P(a.state, 'config.json'))
        self.ans = jload(P(a.state, 'answers.json'))
        self.d = load(a.db, a.config)
        if self.cfg.get('claims'):
            from .kb import M1KB
            self.kb = M1KB(self.d, a.config, self.cfg['claims'], a.m1_scripts)
        else:
            self.kb = StubKB(self.d, a.config)
        self.items = {iid(i): i for i in build_items(self.d)}
        self.backend = backends.get(a.backend, P(a.state, 'queue'))
        self.labels = jload(P(a.state, 'labels.json'), {})
        self._import_annotations(getattr(a, 'annotations', None))

    def _import_annotations(self, path):
        """Reuse stance labels another thread already made (no re-labeling cost).
        Tolerant: a row matches an item if it shares a message id with H's reply turn, or its timestamp is within
        2 s of the reply's first message. Tier read from response/stance/tier/reaction/label if it is one of the 6."""
        if not path or not os.path.exists(path):
            return
        by_id, by_ts = {}, {}
        for line in open(path, encoding='utf-8'):
            try:
                row = json.loads(line)
            except Exception:
                continue
            tier = next((row.get(f) for f in ('response', 'stance', 'tier', 'reaction', 'label') if row.get(f) in TIER_ORDER), None)
            if not tier:
                continue
            for f in ('msg_ids', 'message_ids', 'source_msg_ids', 'kb_msg_ids', 'ids'):
                for x in row.get(f) or []:
                    by_id[str(x)] = tier
            for f in ('ts', 'start_ts', 'turn_ts', 'reply_ts'):
                if isinstance(row.get(f), (int, float)):
                    by_ts[round(row[f])] = tier
        n = 0
        for k, an in self.ans.items():
            if k in self.labels:
                continue
            t = next((by_id[str(i)] for i in an.get('reply_ids', []) if str(i) in by_id), None)
            if t is None and an.get('reply_ts'):
                t = next((by_ts[x] for x in range(round(an['reply_ts']) - 2, round(an['reply_ts']) + 3) if x in by_ts), None)
            if t:
                self.labels[k] = t; n += 1
        if n:
            log(self.state, {'event': 'labels_imported', 'n': n, 'from': os.path.basename(path)})

    def predict(self, tag, ids, rules, variant='full'):
        """Returns {item: pred dict} for finished jobs; queues the rest."""
        jobs = {}
        for k in ids:
            text, meta = packer.build(self.d, self.kb, self.items[k], variant, rules=rules)
            packer.assert_point_in_time(meta, text, FORBIDDEN)
            jobs[f'pred__{tag}__{k}'] = prompts.PREDICTOR.format(tier_def=prompts.TIER_DEF, packet=text)
        res = self._cached(jobs, 'predictor')
        out = {}
        for jid, txt in res.items():
            try:
                out[jid.split('__')[-1]] = json.loads(re.search(r'\{.*\}', txt, re.S).group(0))
            except Exception:
                out[jid.split('__')[-1]] = None
        return out, len(jobs)

    def judge(self, tag, preds):
        """preds: {item: pred}. One anonymous candidate per item. Returns {item: (sim, tier)} when done."""
        ids = sorted(k for k, p in preds.items() if p and p.get('examples'))
        jobs = {}
        rng = random.Random(tag)
        keys = {}
        for b in range(0, len(ids), JUDGE_BATCH):
            blocks = []
            for k in ids[b:b + JUDGE_BATCH]:
                an = self.ans[k]
                cand = max(preds[k]['examples'], key=lambda e: e.get('p', 0))['text']
                real = ' / '.join(an['reply'])
                xy = [('real', real), ('fake', cand)]; rng.shuffle(xy)
                keys[k] = xy[0][0]
                blocks.append('\n'.join([f'### 条目 {k}', '上下文：', *an['context'], f'真实回复：{real}', '候选：', f'A. {cand}',
                                         f'辨真 X：{xy[0][1]}', f'辨真 Y：{xy[1][1]}']))
            jobs[f'judge__{tag}__b{b // JUDGE_BATCH:02d}'] = prompts.JUDGE.format(tier_def=prompts.TIER_DEF, items='\n\n'.join(blocks))
        res = self._cached(jobs, 'judge')
        out = {}
        for txt in res.values():
            try:
                arr = json.loads(re.search(r'\[.*\]', txt, re.S).group(0))
            except Exception:
                continue
            for j in arr:
                k = j.get('item')
                if k not in keys:
                    continue
                if k not in self.labels and j.get('tier') in TIER_ORDER:
                    self.labels[k] = j['tier']          # first label wins: tiers stay fixed across rounds
                c = (j.get('cand') or {}).get('A') or {}
                out[k] = dict(sim=c.get('sim'), discrim=int((j.get('real_guess') == 'X') == (keys[k] == 'real')))
        jsave(P(self.state, 'labels.json'), self.labels)
        return out, len(jobs)

    def _cached(self, jobs, role):
        cache_dir = P(self.state, 'outputs')
        os.makedirs(cache_dir, exist_ok=True)
        have, todo = {}, {}
        for jid, p in jobs.items():
            f = os.path.join(cache_dir, jid + '.txt')
            if os.path.exists(f):
                have[jid] = open(f, encoding='utf-8').read()
            else:
                todo[jid] = p
        if todo:
            got = self.backend.run({f'{role}__{j}': p for j, p in todo.items()}, role=role)
            for jid, txt in got.items():
                j = jid.split('__', 1)[1]
                open(os.path.join(cache_dir, j + '.txt'), 'w', encoding='utf-8').write(txt)
                have[j] = txt
        return have

    def item_scores(self, preds, judged):
        rows = {}
        for k, p in preds.items():
            if not p or k not in judged:
                continue
            an = self.ans[k]
            real = 'none' if an['bucket'] == len(BUCKETS) else self.labels.get(k)
            pr = min(.999, max(.001, float(p.get('p_reply_24h', .5) or .5)))
            reac = norm(p.get('reaction', {}), prompts.TIERS)
            t6 = [1 - pr] + [pr * x for x in reac]
            ll = -math.log(max(1e-3, t6[TIER_ORDER.index(real)])) if real else None
            sim = judged[k]['sim']
            if sim is None:
                continue
            rows[k] = dict(sim=float(sim), ll=ll, p_reply=pr, real=real, discrim=judged[k]['discrim'],
                           pred_tier=TIER_ORDER[max(range(6), key=lambda i: t6[i])],
                           pred_text=max(p.get('examples') or [{'text': ''}], key=lambda e: e.get('p', 0))['text'])
        return rows


def objective(rows):
    if not rows:
        return None
    lls = [r['ll'] for r in rows.values() if r['ll'] is not None]
    return sum(r['sim'] for r in rows.values()) / len(rows) / 3 - LL_W * (sum(lls) / len(lls) if lls else 0)


def paired_gain(base, cand, n_boot=2000, seed=0):
    ks = [k for k in cand if k in base]
    if not ks:
        return 0.0, 0.0, 0

    def u(r):
        return r['sim'] / 3 - LL_W * (r['ll'] if r['ll'] is not None else 0)
    d = [u(cand[k]) - u(base[k]) for k in ks]
    rng = random.Random(seed)
    wins = sum(1 for _ in range(n_boot) if sum(rng.choice(d) for _ in d) > 0)
    return sum(d) / len(d), wins / n_boot, len(d)


# ---------------- optimizer ----------------
def digest(ctx, rows, ids):
    lines = []
    for k in ids:
        if k not in rows:
            continue
        r, an = rows[k], ctx.ans[k]
        lines.append(f"【{k}】{an['T_local']} 她那边\n  上下文末尾：{' | '.join(an['context'][-4:])}\n"
                     f"  模型：{r['pred_tier']}「{r['pred_text'][:80]}」 p(回)={r['p_reply']:.2f}\n"
                     f"  真实：{r['real']}「{' / '.join(an['reply'])[:80]}」  相似分 {r['sim']:.0f}")
    return '\n'.join(lines)


def stats(rows):
    c = collections.Counter((r['pred_tier'], r['real']) for r in rows.values())
    return (f"n={len(rows)}，平均相似分 {sum(r['sim'] for r in rows.values())/max(1,len(rows)):.2f}/3，"
            f"预测回复概率均值 {sum(r['p_reply'] for r in rows.values())/max(1,len(rows)):.2f}（真实回复率 {sum(1 for r in rows.values() if r['real']!='none')/max(1,len(rows)):.2f}），"
            f"档位（预测→真实）计数：" + '，'.join(f'{a}→{b}×{n}' for (a, b), n in c.most_common(8)))


def her_text_before(ctx, ts):
    return [m.text for m in ctx.d.msgs if m.p == 'H' and m.ts <= ts and m.text]


def check_edits(ctx, edits, rules, batch_ids):
    """Returns (new_rules, accepted_edits, rejected[(edit, reason)])."""
    new = [dict(r) for r in rules]
    ok, bad = [], []
    for e in (edits or [])[:MAX_EDITS]:
        op = e.get('op')
        if op == 'delete':
            if any(r['id'] == e.get('id') for r in new):
                new = [r for r in new if r['id'] != e.get('id')]; ok.append(e)
            else:
                bad.append((e, 'no such rule'))
            continue
        text = (e.get('text') or '').strip()
        ev = [k for k in e.get('evidence', []) if k in batch_ids]
        days = {ctx.ans[k]['T_local'][:10] for k in ev}
        if not text or len(text) > 80:
            bad.append((e, 'empty or >80 chars')); continue
        if len(ev) < 3 or len(days) < 2:
            bad.append((e, f'evidence {len(ev)} items / {len(days)} days (need >=3 / >=2)')); continue
        until = max((ctx.ans[k]['reply_ts'] or ctx.ans[k]['T']) for k in ev)
        her = her_text_before(ctx, until)
        rare = []
        compact = re.sub(r'\s', '', text)
        for k in ev:
            real = re.sub(r'\s', '', ''.join(ctx.ans[k]['reply']))
            for i in range(len(compact) - 3):
                g = compact[i:i + 4]
                if g in real and sum(1 for t in her if g in t) < 3:
                    rare.append(g)
        if rare:
            bad.append((e, f'copies rare phrase from a reply: {rare[:2]}')); continue
        if op == 'modify':
            tgt = next((r for r in new if r['id'] == e.get('id')), None)
            if not tgt:
                bad.append((e, 'no such rule')); continue
            tgt.update(text=text, evidence=ev, learned_until=max(until, tgt['learned_until']))
        else:
            if len([r for r in new if r.get('status', 'active') == 'active']) >= MAX_RULES:
                bad.append((e, f'card full ({MAX_RULES})')); continue
            nid = 'R%d' % (1 + max([int(r['id'][1:]) for r in new] + [0]))
            new.append(dict(id=nid, text=text, evidence=ev, learned_until=until, status='active', why=e.get('why')))
        ok.append(e)
    return new, ok, bad


# ---------------- state machine ----------------
def cmd_step(a):
    ctx = Ctx(a)
    cfg, st = ctx.cfg, ctx.cfg['stage']
    rules = jload(P(a.state, 'rules.json'), [])
    while True:
        r, name = st['round'], st['name']
        rd = P(a.state, 'rounds', f'r{r:02d}')
        if name == 'baseline_val':
            preds, n = ctx.predict(f'val_r{r:02d}_cur', cfg['val'], rules)
            if len(preds) < n:
                return pending(ctx, f'验证集基线预测 {len(preds)}/{n}')
            judged, nj = ctx.judge(f'val_r{r:02d}_cur', preds)
            rows = ctx.item_scores(preds, judged)
            if len(rows) < len([p for p in preds.values() if p]) * 0.9:
                return pending(ctx, f'验证集基线盲评 ({len(rows)} 条已评)')
            jsave(P(a.state, 'val_current.json'), rows)
            log(a.state, {'event': 'val_baseline', 'round': r, 'J': objective(rows), 'n': len(rows)})
            st.update(name='train')
        elif name == 'train':
            if r >= cfg['rounds']:
                st.update(name='test'); continue
            pool = cfg['train']
            batch = sorted(random.Random(cfg['seed'] * 1000 + r).sample(pool, min(cfg['train_batch'], len(pool))))
            jsave(P(rd, 'train_batch.json'), batch)
            preds, n = ctx.predict(f'train_r{r:02d}', batch, rules)
            if len(preds) < n:
                return pending(ctx, f'第 {r} 轮训练批预测 {len(preds)}/{n}')
            judged, _ = ctx.judge(f'train_r{r:02d}', preds)
            rows = ctx.item_scores(preds, judged)
            if len(rows) < len([p for p in preds.values() if p]) * 0.9:
                return pending(ctx, f'第 {r} 轮训练批盲评')
            jsave(P(rd, 'train_rows.json'), rows)
            log(a.state, {'event': 'train', 'round': r, 'J': objective(rows), 'n': len(rows)})
            st.update(name='optimize')
        elif name == 'optimize':
            batch = jload(P(rd, 'train_batch.json'))
            rows = jload(P(rd, 'train_rows.json'))
            rtxt = '\n'.join(f"{x['id']}: {x['text']}" for x in rules if x.get('status', 'active') == 'active') or '（空）'
            prompt = prompts.OPTIMIZER.format(max_edits=MAX_EDITS, max_rules=MAX_RULES, rules=rtxt,
                                              digest=digest(ctx, rows, batch), stats=stats(rows))
            res = ctx._cached({f'opt__r{r:02d}': prompt}, 'optimizer')
            if not res:
                return pending(ctx, f'第 {r} 轮优化器')
            try:
                prop = json.loads(re.search(r'\{.*\}', res[f'opt__r{r:02d}'], re.S).group(0))
            except Exception:
                prop = {'edits': []}
            cand, ok, bad = check_edits(ctx, prop.get('edits'), rules, set(batch))
            jsave(P(rd, 'proposal.json'), dict(diagnosis=prop.get('diagnosis'), accepted_by_checker=ok,
                                               rejected_by_checker=[dict(edit=e, reason=why) for e, why in bad], candidate=cand))
            log(a.state, {'event': 'proposal', 'round': r, 'diagnosis': prop.get('diagnosis'), 'n_ok': len(ok),
                          'rejected': [why for _, why in bad]})
            if not ok:
                log(a.state, {'event': 'round_end', 'round': r, 'result': 'no_valid_edit'})
                st.update(round=r + 1, name='train')
            else:
                st.update(name='val_cand')
        elif name == 'val_cand':
            cand = jload(P(rd, 'proposal.json'))['candidate']
            preds, n = ctx.predict(f'val_r{r:02d}_cand', cfg['val'], cand)
            if len(preds) < n:
                return pending(ctx, f'第 {r} 轮候选规则的验证集预测 {len(preds)}/{n}')
            judged, _ = ctx.judge(f'val_r{r:02d}_cand', preds)
            rows = ctx.item_scores(preds, judged)
            if len(rows) < len([p for p in preds.values() if p]) * 0.9:
                return pending(ctx, f'第 {r} 轮验证集盲评')
            base = jload(P(a.state, 'val_current.json'))
            gain, pwin, npair = paired_gain(base, rows, seed=r)
            accept = pwin >= ACCEPT_P and gain >= MIN_GAIN
            if accept:
                rules = cand
                jsave(P(a.state, 'rules.json'), rules)
                jsave(P(a.state, 'val_current.json'), rows)
            log(a.state, {'event': 'decision', 'round': r, 'accepted': accept, 'val_gain': round(gain, 4), 'p_improve': pwin,
                          'n_pairs': npair, 'J_cand': objective(rows), 'J_base': objective(base),
                          'rules_now': [x['text'] for x in rules]})
            st.update(round=r + 1, name='train')
        elif name == 'test':
            out = {}
            for tag, rl, var in (('final_rules', rules, 'full'), ('no_rules', [], 'full'), ('control', [], 'control_generic')):
                preds, n = ctx.predict(f'test_{tag}', cfg['test'], rl, var)
                if len(preds) < n:
                    return pending(ctx, f'测试集预测（{tag}）{len(preds)}/{n}')
                judged, _ = ctx.judge(f'test_{tag}', preds)
                rows = ctx.item_scores(preds, judged)
                if len(rows) < len([p for p in preds.values() if p]) * 0.9:
                    return pending(ctx, f'测试集盲评（{tag}）')
                out[tag] = rows
            rep = {tag: dict(J=objective(rows), n=len(rows), sim=sum(x['sim'] for x in rows.values()) / max(1, len(rows)),
                             tier_hit=sum(1 for x in rows.values() if x['pred_tier'] == x['real']) / max(1, len(rows)),
                             discrim=sum(x['discrim'] for x in rows.values()) / max(1, len(rows)),
                             p_reply_bias=sum(x['p_reply'] - (x['real'] != 'none') for x in rows.values()) / max(1, len(rows)))
                   for tag, rows in out.items()}
            g, pw, npair = paired_gain(out['no_rules'], out['final_rules'])
            rep['rules_vs_no_rules'] = dict(gain=g, p_improve=pw, n=npair)
            jsave(P(a.state, 'test_report.json'), rep)
            log(a.state, {'event': 'test', 'report': rep})
            st.update(name='done')
        elif name == 'done':
            jsave(P(a.state, 'config.json'), cfg)
            print(json.dumps(jload(P(a.state, 'test_report.json')), ensure_ascii=False, indent=1))
            return
        jsave(P(a.state, 'config.json'), cfg)


def pending(ctx, what):
    jsave(P(ctx.state, 'config.json'), ctx.cfg)
    todo = os.listdir(P(ctx.state, 'queue', 'todo')) if os.path.isdir(P(ctx.state, 'queue', 'todo')) else []
    done = set(os.listdir(P(ctx.state, 'queue', 'done'))) if os.path.isdir(P(ctx.state, 'queue', 'done')) else set()
    waiting = [t for t in todo if t[:-4] + '.json' not in done]
    print(f'等待：{what}；队列里还有 {len(waiting)} 个任务没结果')
    return waiting


def cmd_status(a):
    cfg = jload(P(a.state, 'config.json'))
    print('stage', cfg['stage'])
    for line in open(P(a.state, 'history.jsonl'), encoding='utf-8'):
        print(line.rstrip()[:300])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['init', 'step', 'status'])
    ap.add_argument('--db'); ap.add_argument('--config'); ap.add_argument('--state', required=True)
    ap.add_argument('--claims'); ap.add_argument('--m1-scripts', default='/mnt/project-files/relic/code/m1/scripts')
    ap.add_argument('--backend', default='queue')
    ap.add_argument('--train-batch', type=int, default=20); ap.add_argument('--n-val', type=int, default=20)
    ap.add_argument('--n-test', type=int, default=20); ap.add_argument('--rounds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--annotations', default='/mnt/project-files/relic/annotations/dyad_turns_v1.jsonl',
                    help='existing stance labels to reuse instead of paying the judge to re-label')
    a = ap.parse_args()
    {'init': cmd_init, 'step': cmd_step, 'status': cmd_status}[a.cmd](a)
