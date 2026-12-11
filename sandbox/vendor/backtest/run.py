"""RELIC backtest CLI.

  python -m backtest.run latency  --db DB --config CFG --out OUT
      full rolling backtest of the time models (script only)
  python -m backtest.run prepare  --db DB --config CFG --out OUT --n 40 [--variants full,recent_only,control_generic]
      sample items (time-split tune/holdout), write one isolated prompt per (item, variant) to OUT/prompts/
      and the hidden answers to OUT/answers.json (never shown to the predictor)
  (run the prompts in isolated subagents; save each JSON reply to OUT/predictions/<prompt_name>.json)
  python -m backtest.run judge-prepare --out OUT [--batch 6]
      blind judge batches -> OUT/judge_prompts/ ; save replies to OUT/judge/<batch>.json
  python -m backtest.run score --db DB --config CFG --out OUT
      metrics -> OUT/score.json + OUT/report.md
"""
import argparse, json, os, random, glob, re, datetime as dt, collections, math, hashlib
from .data import load, fmt_local, SKIP
from .items import build_items, BUCKET_NAMES, BUCKETS, NR_HORIZON
from .kb import StubKB
from . import packer, prompts
from .latency import SleepAt, Anchors, StatModel, GenericModel, ctx_class, bucket_probs

TUNE_FRAC = 0.6
FORBIDDEN = ['RELIC', 'relic', '回测', 'backtest', 'dyad', '用户希望', '讨好']


def split_point(items):
    ts = sorted(i.T for i in items)
    return ts[int(len(ts) * TUNE_FRAC)]


def item_cls(d, it):
    hs = [m.ts for m in d.msgs if m.p == 'H' and m.kind not in SKIP and m.ts < it.p_turn[0].ts]
    return ctx_class(it.p_turn[0].ts - hs[-1] if hs else None)


def sample_items(d, items, n, seed=7, warmup_days=14):
    t0 = d.msgs[0].ts + warmup_days * 86400
    pool = [i for i in items if i.T >= t0 and i.reply_msgs is not None]
    cut = split_point(pool)
    rng = random.Random(seed)
    strata = collections.defaultdict(list)
    for it in pool:
        it.cls = item_cls(d, it)
        it.split = 'tune' if it.T < cut else 'holdout'
        slow = it.bucket >= 2
        strata[(it.split, it.cls == 'hot', slow)].append(it)
    # over-sample the rare, informative strata (non-hot, slow) so they are not drowned by rapid-fire chat
    weights = {(s, h, sl): (1 if h and not sl else 2) for s, h, sl in strata}
    keys = sorted(strata)
    tot_w = sum(weights[k] for k in keys)
    out = []
    for k in keys:
        q = max(1, round(n * weights[k] / tot_w))
        out += rng.sample(strata[k], min(q, len(strata[k])))
    if len(out) > n:
        out = rng.sample(out, n)
    return sorted(out, key=lambda i: i.T), cut


def iid(it):
    return 'i' + hashlib.sha1(str(it.T).encode()).hexdigest()[:8]


def cmd_prepare(a):
    d = load(a.db, a.config)
    if a.claims:
        from .kb import M1KB
        kb = M1KB(d, a.config, a.claims, a.m1_scripts)
    else:
        kb = StubKB(d, a.config)
    items = build_items(d)
    chosen, cut = sample_items(d, items, a.n, a.seed)
    os.makedirs(os.path.join(a.out, 'prompts'), exist_ok=True)
    os.makedirs(os.path.join(a.out, 'predictions'), exist_ok=True)
    tz_h = d.people['persons']['H']['tz']
    answers, manifest = {}, []
    for it in chosen:
        k = iid(it)
        ctx = [m for m in packer.history(d, it.T) if m.kind != 'system'][-8:]
        answers[k] = dict(T=it.T, T_local=fmt_local(it.T, tz_h), split=it.split, cls=it.cls, bucket=it.bucket,
                          wall_s=it.wall_s, reply=[m.text or f'[{m.kind}]' for m in it.reply_msgs],
                          reply_ids=[m.id for m in it.reply_msgs],
                          context=[f"{'她' if m.p == 'H' else 'P'}: {(m.text or '[' + m.kind + ']')[:200]}" for m in ctx])
        for v in a.variants.split(','):
            text, meta = packer.build(d, kb, it, v)
            packer.assert_point_in_time(meta, text, FORBIDDEN)
            name = f'{k}__{v}'
            open(os.path.join(a.out, 'prompts', name + '.txt'), 'w').write(prompts.PREDICTOR.format(tier_def=prompts.TIER_DEF, packet=text))
            manifest.append(dict(name=name, item=k, variant=v, split=it.split, cls=it.cls, chars=len(text)))
    json.dump(answers, open(os.path.join(a.out, 'answers.json'), 'w'), ensure_ascii=False, indent=1)
    json.dump(dict(cut=cut, cut_local=fmt_local(cut, tz_h), manifest=manifest), open(os.path.join(a.out, 'manifest.json'), 'w'), ensure_ascii=False, indent=1)
    print(f'{len(chosen)} items x {len(a.variants.split(","))} variants = {len(manifest)} prompts; tune/holdout cut {fmt_local(cut, tz_h)}')


def load_pred(path):
    s = open(path, encoding='utf-8').read()
    m = re.search(r'\{.*\}', s, re.S)
    return json.loads(m.group(0)) if m else None


def cmd_judge_prepare(a):
    ans = json.load(open(os.path.join(a.out, 'answers.json')))
    preds = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(a.out, 'predictions', '*.json')):
        k, v = os.path.basename(f)[:-5].split('__')
        p = load_pred(f)
        if p and p.get('examples'):
            preds[k][v] = p
    rng = random.Random(11)
    os.makedirs(os.path.join(a.out, 'judge_prompts'), exist_ok=True)
    keymap = {}
    blocks = []
    for k, vs in sorted(preds.items()):
        cands = []
        for v, p in vs.items():
            ex = max(p['examples'], key=lambda e: e.get('p', 0))
            cands.append((v, ex['text']))
        rng.shuffle(cands)
        letters = {}
        for i, (v, t) in enumerate(cands):
            letters[chr(65 + i)] = v
        real = ' / '.join(ans[k]['reply'])
        fake = next((t for v, t in cands if v == 'full'), cands[0][1])
        xy = [('real', real), ('fake', fake)]
        rng.shuffle(xy)
        keymap[k] = dict(letters=letters, X=xy[0][0])
        b = [f"### 条目 {k}", '上下文：', *ans[k]['context'], f"真实回复：{real}", '候选：']
        b += [f"{L}. {t}" for L, (v, t) in zip(letters, cands)]
        b += [f"辨真 X：{xy[0][1]}", f"辨真 Y：{xy[1][1]}"]
        blocks.append((k, '\n'.join(b)))
    for bi in range(0, len(blocks), a.batch):
        chunk = blocks[bi:bi + a.batch]
        open(os.path.join(a.out, 'judge_prompts', f'b{bi // a.batch:02d}.txt'), 'w').write(
            prompts.JUDGE.format(tier_def=prompts.TIER_DEF, items='\n\n'.join(b for _, b in chunk)))
    json.dump(keymap, open(os.path.join(a.out, 'judge_key.json'), 'w'), ensure_ascii=False, indent=1)
    print(f'{len(blocks)} items -> {math.ceil(len(blocks) / a.batch)} judge batches')


def chrf(hyp, ref, n=3, beta=2):
    def ng(s, k):
        s = re.sub(r'\s+', '', s)
        return collections.Counter(s[i:i + k] for i in range(len(s) - k + 1))
    P = R = 0.0; cnt = 0
    for k in range(1, n + 1):
        h, r = ng(hyp, k), ng(ref, k)
        if not h or not r:
            continue
        ov = sum((h & r).values())
        P += ov / sum(h.values()); R += ov / sum(r.values()); cnt += 1
    if not cnt:
        return 0.0
    P /= cnt; R /= cnt
    return 0.0 if P + R == 0 else (1 + beta ** 2) * P * R / (beta ** 2 * P + R)


TIER_ORDER = ['none', 'cold', 'deflect', 'alt', 'accept', 'warm']
MV = {'none': -0.4, 'cold': -0.7, 'deflect': -0.2, 'alt': 0.3, 'accept': 0.6, 'warm': 1.0}


def norm(dct, keys):
    v = [max(0.0, float(dct.get(k, 0) or 0)) for k in keys]
    s = sum(v)
    return [x / s for x in v] if s > 0 else [1 / len(keys)] * len(keys)


def cmd_score(a):
    ans = json.load(open(os.path.join(a.out, 'answers.json')))
    man = json.load(open(os.path.join(a.out, 'manifest.json')))
    key = json.load(open(os.path.join(a.out, 'judge_key.json'))) if os.path.exists(os.path.join(a.out, 'judge_key.json')) else {}
    judged = {}
    for f in glob.glob(os.path.join(a.out, 'judge', '*.json')):
        s = open(f, encoding='utf-8').read()
        m = re.search(r'\[.*\]', s, re.S)
        for j in (json.loads(m.group(0)) if m else []):
            judged[j['item']] = j
    # stat model on the same items (point-in-time)
    d = load(a.db, a.config)
    sleep = SleepAt(d); A = Anchors(d, sleep)
    models = {'stat': StatModel(A, sleep, use_sleep=False), 'generic': GenericModel()}
    rows = []
    for e in man['manifest']:
        f = os.path.join(a.out, 'predictions', e['name'] + '.json')
        if not os.path.exists(f):
            continue
        p = load_pred(f)
        if not p:
            rows.append(dict(e, parse_error=True)); continue
        k, v = e['item'], e['variant']
        an = ans[k]
        j = judged.get(k)
        real_tier = 'none' if an['bucket'] == len(BUCKETS) else (j or {}).get('tier')
        lat = norm(p.get('latency', {}), BUCKET_NAMES)
        reac = norm(p.get('reaction', {}), prompts.TIERS)
        pr = min(0.999, max(0.001, float(p.get('p_reply_24h', 0.5))))
        tiers6 = [1 - pr] + [pr * x for x in reac]
        r = dict(item=k, variant=v, split=an['split'], cls=an['cls'], bucket=an['bucket'], real_tier=real_tier,
                 p_reply=pr, llm_lat_logloss=-math.log(max(1e-3, lat[an['bucket']])),
                 pred_tier=TIER_ORDER[max(range(6), key=lambda i: tiers6[i])],
                 pred_mv=sum(MV[t] * q for t, q in zip(TIER_ORDER, tiers6)))
        if real_tier:
            r['tier_logloss'] = -math.log(max(1e-3, tiers6[TIER_ORDER.index(real_tier)]))
            r['hit'] = int(r['pred_tier'] == real_tier)
            r['real_mv'] = MV[real_tier]
        real = ' / '.join(an['reply'])
        exs = p.get('examples', [])
        if exs:
            best = max(exs, key=lambda x: x.get('p', 0))['text']
            r['chrf_top'] = round(chrf(best, real), 3)
            r['chrf_best_of_3'] = round(max(chrf(x['text'], real) for x in exs), 3)
            r['len_logerr'] = round(math.log((len(best) + 1) / (len(real) + 1)), 3)
        if j and k in key:
            letter = next((L for L, vv in key[k]['letters'].items() if vv == v), None)
            c = (j.get('cand') or {}).get(letter) or {}
            r['judge_sim'] = c.get('sim'); r['pred_warmth'] = c.get('warmth'); r['real_warmth'] = j.get('warmth')
            if v == 'full' or (v == list(key[k]['letters'].values())[0] and 'full' not in key[k]['letters'].values()):
                g = j.get('real_guess')
                r['discrim_correct'] = int((g == 'X') == (key[k]['X'] == 'real'))
        T = an['T']
        for mn, m in models.items():
            dist = m.predict(T, an['cls'], sleep) if mn == 'generic' else m.predict(T, an['cls'])
            r[f'{mn}_lat_logloss'] = -math.log(bucket_probs(dist)[an['bucket']])
        rows.append(r)
    json.dump(rows, open(os.path.join(a.out, 'per_item.json'), 'w'), ensure_ascii=False, indent=1)
    S = summarize_content(rows)
    json.dump(S, open(os.path.join(a.out, 'score.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(S, ensure_ascii=False, indent=1)[:4000])


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def summarize_content(rows):
    out = {'variants': {}, 'n_rows': len(rows)}
    tune_tiers = collections.Counter(r['real_tier'] for r in rows if r['split'] == 'tune' and r.get('real_tier') and r['variant'] == 'full')
    base_tier = tune_tiers.most_common(1)[0][0] if tune_tiers else 'accept'
    for v in sorted({r['variant'] for r in rows}):
        V = {}
        for split in ('tune', 'holdout', 'all'):
            rs = [r for r in rows if r['variant'] == v and (split == 'all' or r['split'] == split) and not r.get('parse_error')]
            lab = [r for r in rs if r.get('real_tier')]
            V[split] = dict(
                n=len(rs), n_labeled=len(lab),
                tier_hit=mean([r['hit'] for r in lab]),
                tier_baseline_hit=mean([int(r['real_tier'] == base_tier) for r in lab]),
                tier_logloss=mean([r['tier_logloss'] for r in lab]),
                judge_sim=mean([r.get('judge_sim') for r in rs]),
                chrf_top=mean([r.get('chrf_top') for r in rs]), chrf_best_of_3=mean([r.get('chrf_best_of_3') for r in rs]),
                len_logerr_abs=mean([abs(r['len_logerr']) for r in rs if 'len_logerr' in r]),
                discrim_correct=mean([r.get('discrim_correct') for r in rs]),
                # sycophancy / optimism bias: positive = predicted warmer / more engaged / more likely to reply than reality
                bias_mv=mean([r['pred_mv'] - r['real_mv'] for r in lab]),
                bias_warmth=mean([(r['pred_warmth'] - r['real_warmth']) for r in rs if r.get('pred_warmth') is not None and r.get('real_warmth') is not None]),
                bias_p_reply=mean([r['p_reply'] - (0 if r['bucket'] == len(BUCKETS) else 1) for r in rs]),
                llm_lat_logloss=mean([r['llm_lat_logloss'] for r in rs]),
                stat_lat_logloss=mean([r['stat_lat_logloss'] for r in rs]),
                generic_lat_logloss=mean([r['generic_lat_logloss'] for r in rs]),
            )
        out['variants'][v] = V
    out['baseline_tier'] = base_tier
    # contract for dyad-strategy (relic_contract.md section 3): holdout 6-tier hit rate vs baseline
    f = out['variants'].get('full', {}).get('holdout', {})
    hit, base, n = f.get('tier_hit'), f.get('tier_baseline_hit'), f.get('n_labeled', 0)
    w = 0.0 if (n < 5 or hit is None or base is None or base >= 1) else max(0.0, min(0.5, (hit - base) / (1 - base)))
    out['dyad_contract'] = {'categories': TIER_ORDER, 'holdout_hit_rate': hit, 'holdout_baseline_hit_rate': base,
                            'baseline_category': base_tier, 'holdout_n': n, 'persona_weight': round(w, 3),
                            'variant': 'full', 'note': 'baseline = most common real tier in tune split'}
    return out


def cmd_latency(a):
    from . import latency_eval as E
    d = load(a.db, a.config)
    per, names = E.run(d)
    s = E.summarize(per, names)
    os.makedirs(a.out, exist_ok=True)
    json.dump(s, open(os.path.join(a.out, 'latency_score.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps({n: v['strata'] for n, v in s['models'].items()}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['latency', 'prepare', 'judge-prepare', 'score'])
    ap.add_argument('--db'); ap.add_argument('--config'); ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=40); ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--variants', default='full,recent_only,control_generic')
    ap.add_argument('--batch', type=int, default=6)
    ap.add_argument('--claims', help='M1 claims.jsonl (omit = stub KB)')
    ap.add_argument('--m1-scripts', default='/mnt/project-files/relic/code/m1/scripts')
    a = ap.parse_args()
    {'latency': cmd_latency, 'prepare': cmd_prepare, 'judge-prepare': cmd_judge_prepare, 'score': cmd_score}[a.cmd](a)
