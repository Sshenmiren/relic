"""v4: weekly from-scratch character portraits + optimizing HOW portraits are written.

What changed vs fit3 (which edited one portrait from train errors and drifted):
  - A portrait is regenerated FROM SCRATCH every week W (W = c0 + 7k days) using only what was knowable before W:
    admissible KB facts (known_at < W), chat samples (< W), and script-computed style stats over the 60 days before W
    (language mix separated into Cantonese-specific vs traditional-Mandarin, length, burst size, emoji, '?'-only...).
    Each cut point T uses the latest portrait with W <= T.  -> no future can leak into any portrait.
  - What the optimizer edits is the WRITING GUIDE (写作要点) the portrait builder follows, not a portrait. A bad guide
    edit is re-grounded in data at every rebuild instead of being copied verbatim into one text.
  - Optional self-report arm: her questionnaire (with its own known_at) is given to the builder for weeks after it is known.
  - Scores are also reported split by `interrupted` (P cut in while she was still typing).
Everything else (time split, 3 samples, 90 val, null-run noise gate, refresh after accept, test once) is fit2/fit3's.
"""
import argparse, json, os, random, re, math, collections, statistics
from . import fit2, fit3, prompts, packer
from .fit2 import P, jload, jsave, log, paired_gain, null_se, objective, stats, pending
from .data import fmt_local, SKIP

WEEK = 7 * 86400
TRAIN_DAYS = 30
PERSONA_MAX = 1800
TRAIN_BATCH = 40
N_SAMPLES = 3
MAX_GUIDE = 10

CANTO = set('係唔咩佢哋嘅喺冇咗啲嚟噉嗰乜嘢啱攰揾搵睇咪囉喎嘛咋㗎噃吖嗱')
TRAD_ONLY = set('們這個說話對還沒為甚麼會時間學關係開發樣嗎點覺寫讀買賣見聽變邊電話聲氣愛歡頭髮讓應該親實際問題')

GUIDE0 = [
    '语言比例严格按“脚本统计”写：粤语专用字的比例低，就写“你大多用繁体中文的普通话说法，偶尔夹几个粤语字”，不要因为人在香港就把你写成满口粤语。',
    '按样本里的真实比例描述你的回复：大多数是平铺直叙的短回答、确认、问号或表情；互损和抖机灵只在样本里真的常见时才写，并写清楚大概多常见。',
    '写清楚你什么时候会长、会认真，什么时候只回一两个字，用资料里的具体情境说明。',
]

BUILDER4 = """下面是一段长期私聊里某个人（下文称“你”）的资料：脚本算出的说话统计、从聊天里提取并核实过的事实、你在不同日子的真实聊天片段{sr_note}。
请写一份“人物小传”，用第二人称直接写给你本人看：通篇用“你”。读的人会把自己当成你，照你的方式回消息。

写作要点（必须遵守）：
- 用自然的中文段落写，像写小说人物设定，不要写成规则清单。{max_len} 字以内。
- 要写到：你是什么样的人、在意什么；你怎么说话（长短、语言和繁简、口头禅、表情、连发）；被调侃、被追问、被关心、被夸、被要求做事、尴尬或愧疚时一般怎么反应；你和 P 的关系怎么一路变过来、到资料末尾是什么状态；你回消息的节奏。
- 只写资料能支持的东西，不确定的写“似乎”“有时”。不要大段引用某一次的原话，只有经常出现的口头禅可以写。
- 资料是合成剧情，反讽和互损多，按真实意图理解。不要评价 P 该怎么做，不要出现“预测”“项目”之类的字样。
{guide}

=== 脚本统计（截至 {asof} 前 60 天，你发的消息） ===
{stats}

=== 已核实的事实（截至 {asof}） ===
{facts}
{sr}
=== 你的聊天片段（按时间抽样，越近抽得越多） ===
{samples}

只输出小传正文。
"""

OPT4 = """你在改进一份“写人物小传的写作要点”。每周都会有人照着这些要点，用当时能知道的资料从头写一份关于“你”（聊天里的“她”）的第二人称小传；
另一个模型读小传 + 聊天材料，代入“你”预测下一句怎么回。下面是【训练集】上的预测和真实回复对照（验证集、测试集你看不到），以及当时用的那份小传。

你的任务：修改写作要点，让以后写出来的小传更能让模型说出像“你”的话。

硬约束（脚本检查，不满足整轮作废）：
1. 最多 3 处改动（add / modify / delete），要点总数不超过 {max_guide} 条，每条不超过 120 字。
2. 要点是“怎么写小传”的指导：该强调什么、怎么描述比例和情境、避免什么写法。不能是针对某条消息的补丁。
3. 每处 add / modify 列出至少 3 个支持它的训练条目编号（evidence），来自至少 2 个不同的日子。
4. 不要把某次真实回复的原话写进要点；常见口头禅可以。
5. 误差看起来随机、或者取决于材料里根本没有的信息（比如她线下在干嘛），就不改（edits 留空）。
6. 要点会被用于每一周重写，所以只写对所有时期都成立的写法；具体结论应该由写的人从当时资料里得出。

当前写作要点：
{guide}

本轮训练集用到的小传（其中一周的版本，供参考）：
{persona}

本轮训练集对照（上下文末尾、模型以她身份的心理活动、模型预测档位和首选原话、真实档位和真实回复、判官相似分 0-3）：
{digest}

整体统计：{stats}

只输出一个 JSON 对象：
{{"diagnosis": "一两句话：小传让模型误解她的主要地方", "edits": [{{"op": "add|modify|delete", "idx": 修改或删除时填要点序号(从1开始), "text": "新要点", "evidence": ["i1234abcd", ...], "why": "一句话"}}]}}
"""


def style_stats(d, W, days=60):
    hs = [m for m in d.msgs if m.p == 'H' and W - days * 86400 <= m.ts < W and m.kind not in SKIP]
    tx = [m.text for m in hs if m.text and not m.text.startswith('[')]
    if not tx:
        return '（样本不足）'
    n = len(tx)
    canto = sum(1 for t in tx if any(ch in CANTO for ch in t)) / n
    trad = sum(1 for t in tx if any(ch in TRAD_ONLY for ch in t)) / n
    lens = [len(t) for t in tx]
    short = sum(1 for x in lens if x <= 4) / n
    q_only = sum(1 for t in tx if re.fullmatch(r'[？?！!。.\s]+', t)) / n
    emoji = sum(1 for t in tx if re.search(r'[\U0001F300-\U0001FAFF❤]', t)) / n
    laugh = sum(1 for t in tx if re.search(r'哈哈|hh|嘻嘻|笑死|呵呵', t)) / n
    eng = sum(1 for t in tx if re.fullmatch(r'[A-Za-z0-9\s\W]+', t) and re.search(r'[A-Za-z]', t)) / n
    react = sum(1 for m in hs if m.kind == 'reaction') / max(1, len(hs))
    # bursts: consecutive H msgs
    bursts, cur, prev = [], 0, None
    for m in d.msgs:
        if not (W - days * 86400 <= m.ts < W) or m.kind in SKIP:
            continue
        if m.p == 'H':
            cur += 1
        elif cur:
            bursts.append(cur); cur = 0
    top = collections.Counter(t.strip() for t in tx if len(t.strip()) <= 6).most_common(15)
    return '\n'.join([
        f'- 共 {n} 条文字消息；每条中位 {statistics.median(lens):.0f} 字，75 分位 {sorted(lens)[n * 3 // 4]} 字；≤4 字的占 {short:.0%}',
        f'- 含粤语专用字（係唔咩佢嘅喺冇咗…）的消息占 {canto:.0%}；含明显繁体字的占 {trad:.0%}（其余多为繁体或简繁混用的普通话说法）',
        f'- 只有问号/标点的占 {q_only:.0%}；带 emoji 的占 {emoji:.0%}；带笑声词（哈哈/hh/嘻嘻/笑死/呵呵）的占 {laugh:.0%}；英文为主的占 {eng:.0%}',
        f'- 用“点表情回应”代替打字的占你全部动作的 {react:.0%}',
        f'- 一次连发条数中位 {statistics.median(bursts) if bursts else 1:.0f}，90 分位 {sorted(bursts)[len(bursts) * 9 // 10] if bursts else 1}',
        '- 最常见的短消息（出现次数）：' + '，'.join(f'「{t}」×{c}' for t, c in top),
    ])


class Ctx4(fit3.Ctx3):
    def __init__(self, a):
        super().__init__(a)
        from .fit import Ctx as NewCtx
        if getattr(a, 'annotations', None):
            NewCtx._import_annotations(self, a.annotations)
            jsave(P(self.state, 'labels.json'), self.labels)

    # ----- portraits -----
    def week_of(self, T):
        c0 = self.cfg['c0']
        return c0 + WEEK * math.floor((T - c0) / WEEK) if T >= c0 else None

    def build_prompt(self, W, guide, with_sr):
        tz = self.d.people['persons']['H']['tz']
        her = lambda t: re.sub(r'(?<![A-Za-z])H(?![A-Za-z])', '你', t).replace('她', '你')
        facts = [c for c in self.kb.snapshot(W - 1) if c.source != 'config' or c.subject == 'H']
        ftxt = '\n'.join(f'- {her(c.text)}' for c in sorted(facts, key=lambda c: c.known_at))
        msgs = [m for m in self.d.msgs if m.ts < W and m.text and m.kind not in SKIP]
        pairs = [(msgs[i - 1], m) for i, m in enumerate(msgs) if i and m.p == 'H' and msgs[i - 1].p == 'P']
        rng = random.Random(int(W))
        byday = collections.defaultdict(list)
        for a_, b_ in pairs:
            byday[fmt_local(b_.ts, tz)[:10]].append((a_, b_))
        pick = []
        for day in sorted(byday):
            age = (W - self.d.msgs[0].ts) if False else (W - max(b.ts for _, b in byday[day])) / 86400
            k = 8 if age <= 30 else 3
            pick += rng.sample(byday[day], min(k, len(byday[day])))
        if len(pick) > 400:
            pick = sorted(rng.sample(pick, 400), key=lambda x: x[1].ts)
        stxt = '\n'.join(f"[{fmt_local(b.ts, tz)[:10]}] P: {a.text[:80]} → 你: {b.text[:80]}" for a, b in pick)
        sr, sr_note = '', ''
        if with_sr and hasattr(self.kb, 'self_reports'):
            rows = self.kb.self_reports(W - 1)
            if rows:
                sr = '\n=== 你自己填的问卷（自我描述，不一定和你实际做法一致；跟聊天表现冲突时以聊天为准） ===\n' + \
                     '\n'.join(f"- {her(c['text'])}" for c in rows) + '\n'
                sr_note = '，以及你自己填的一份问卷'
        g = '\n'.join(f'- {x}' for x in guide)
        return BUILDER4.format(sr_note=sr_note, max_len=PERSONA_MAX - 100, guide=g, asof=fmt_local(W, tz)[:10],
                               stats=style_stats(self.d, W), facts=ftxt, sr=sr, samples=stxt)

    def portraits(self, weeks, gv, guide, with_sr=False):
        """Returns {W: text} for finished builds (cached by guide version + sr flag)."""
        tag = f'g{gv}' + ('_sr' if with_sr else '')
        jobs = {f'build__{tag}__w{int(W)}': self.build_prompt(W, guide, with_sr) for W in sorted(set(weeks))}
        res = self._cached(jobs, 'optimizer')
        return {int(j.split('__w')[-1]): t.strip()[:PERSONA_MAX] for j, t in res.items() if t.strip()}

    def predict_weekly(self, tag, ids, gv, guide, with_sr=False, ns=1):
        weeks = {k: self.week_of(self.items[k].T) for k in ids}
        need = [w for w in weeks.values() if w is not None]
        pt = self.portraits(need, gv, guide, with_sr)
        if len(pt) < len(set(need)):
            return None
        jobs = {}
        for k in ids:
            it = self.items[k]
            W = weeks[k]
            assert W is not None and W <= it.T, ('portrait from the future', k)
            text, meta = packer.build(self.d, self.kb, it, 'full', rules=[])
            packer.assert_point_in_time(meta, text, fit2.FORBIDDEN)
            pr = fit3.ROLEPLAY.format(persona=pt[int(W)], tier_def=prompts.TIER_DEF, packet=fit3.to_second_person(text))
            for j in range(ns):
                jobs[f'pred__{tag}__s{j}__{k}'] = pr
        res = self._cached(jobs, 'predictor')
        out = {}
        for jid, txt in sorted(res.items()):
            k = jid.split('__')[-1]
            try:
                v = json.loads(re.search(r'\{.*\}', txt, re.S).group(0))
            except Exception:
                v = None
            out.setdefault(k, []).append(v)
        return out


def eval_weekly(ctx, tag, ids, gv, guide, with_sr=False, ns=N_SAMPLES):
    preds = ctx.predict_weekly(tag, ids, gv, guide, with_sr, ns)
    if preds is None or len(preds) < len(ids):
        return None, preds
    judged, _ = ctx.judge(tag, preds)
    rows = ctx.item_scores(preds, judged)
    if len(rows) < len([p for p in preds.values() if any(p)]) * 0.9:
        return None, preds
    return rows, preds


def summ(ctx, rows, subset=None):
    ks = [k for k in rows if subset is None or ctx.ans[k].get('interrupted') == subset]
    if not ks:
        return None
    n = len(ks)
    lls = [rows[k]['ll'] for k in ks if rows[k]['ll'] is not None]
    return dict(n=n, J=objective({k: rows[k] for k in ks}), sim=sum(rows[k]['sim'] for k in ks) / n,
                ll=sum(lls) / max(1, len(lls)), tier_hit=sum(rows[k]['pred_tier'] == rows[k]['real'] for k in ks) / n,
                discrim=sum(rows[k]['discrim'] for k in ks) / n,
                p_reply_bias=sum(rows[k]['p_reply'] - (rows[k]['real'] != 'none') for k in ks) / n)


def cmd_init(a):
    fit2.cmd_init(a)
    cfg = jload(P(a.state, 'config.json'))
    ans = jload(P(a.state, 'answers.json'))
    c0 = cfg['cuts'][0] - TRAIN_DAYS * 86400
    cfg['train'] = [k for k in cfg['train'] if ans[k]['T'] >= c0]
    cfg['c0'] = c0
    cfg['stage'] = {'round': 0, 'name': 'baseline_val'}
    jsave(P(a.state, 'config.json'), cfg)
    jsave(P(a.state, 'guide.json'), dict(version=0, items=GUIDE0))
    jsave(P(a.state, 'guide_v0.json'), dict(version=0, items=GUIDE0))
    print('train pool (last', TRAIN_DAYS, 'days):', len(cfg['train']), '| interrupted in val/test:',
          sum(ans[k]['interrupted'] for k in cfg['val'] + cfg['test']), '/', len(cfg['val'] + cfg['test']))


def check_guide_edits(ctx, edits, guide, batch):
    new = list(guide); ok, bad = [], []
    bs = set(batch)
    for e in (edits or [])[:3]:
        op = e.get('op')
        if op == 'delete':
            i = int(e.get('idx') or 0) - 1
            if 0 <= i < len(new):
                new[i] = None; ok.append(e)
            else:
                bad.append((e, 'no such item'))
            continue
        text = (e.get('text') or '').strip()
        ev = [k for k in e.get('evidence', []) if k in bs]
        days = {ctx.ans[k]['T_local'][:10] for k in ev}
        if not text or len(text) > 120:
            bad.append((e, 'empty or >120')); continue
        if len(ev) < 3 or len(days) < 2:
            bad.append((e, f'evidence {len(ev)}/{len(days)} days')); continue
        cp = fit3.rare_copies(ctx, text, ev)
        if cp:
            bad.append((e, f'copies {cp[:2]}')); continue
        if op == 'modify':
            i = int(e.get('idx') or 0) - 1
            if 0 <= i < len(new) and new[i] is not None:
                new[i] = text; ok.append(e)
            else:
                bad.append((e, 'no such item'))
        else:
            if len([x for x in new if x]) >= MAX_GUIDE:
                bad.append((e, 'guide full')); continue
            new.append(text); ok.append(e)
    return [x for x in new if x], ok, bad


def cmd_step(a):
    ctx = Ctx4(a)
    cfg, st = ctx.cfg, ctx.cfg['stage']
    guide = jload(P(a.state, 'guide.json'))
    v3p = jload(P(a.state, 'persona_v3static.json'))
    while True:
        r, name = st['round'], st['name']
        rd = P(a.state, 'rounds', f'r{r:02d}')
        if name == 'baseline_val':
            runs = []
            for t in ('null_a', 'null_b'):
                rows, _ = eval_weekly(ctx, f'val_{t}', cfg['val'], guide['version'], guide['items'])
                if rows is None:
                    return pending(ctx, f'噪声地板 {t}')
                runs.append(rows)
            g, pw, npair = paired_gain(runs[0], runs[1])
            se = null_se(runs[0], runs[1])
            cfg['noise'] = dict(null_gain=g, null_p=pw, se=se, n=npair)
            jsave(P(a.state, 'val_current.json'), runs[0])
            rec = {'event': 'noise_floor', 'null_gain': round(g, 4), 'null_p_improve': pw, 'se': round(se, 4),
                   'threshold': round(max(fit2.MIN_GAIN, fit2.NOISE_K * se), 4), 'weekly_g0': summ(ctx, runs[0])}
            if v3p:
                static, _ = fit3.run_eval(ctx, 'val_static_v3', cfg['val'], v3p)
                if static is None:
                    return pending(ctx, '静态小传对照')
                g2, pw2, _ = paired_gain(static, runs[0])
                rec.update(static_v3=summ(ctx, static), weekly_vs_static_gain=g2, weekly_vs_static_p=pw2)
            log(a.state, rec)
            st.update(name='train')
        elif name == 'train':
            if r >= cfg['rounds']:
                st.update(name='test'); continue
            batch = sorted(random.Random(cfg['seed'] * 1000 + r).sample(cfg['train'], min(TRAIN_BATCH, len(cfg['train']))))
            jsave(P(rd, 'train_batch.json'), batch)
            rows, preds = eval_weekly(ctx, f'train_r{r:02d}_g{guide["version"]}', batch, guide['version'], guide['items'], ns=1)
            if rows is None:
                return pending(ctx, f'第 {r} 轮训练批')
            jsave(P(rd, 'train_rows.json'), rows)
            jsave(P(rd, 'train_inner.json'), {k: (v[0] or {}).get('inner') for k, v in preds.items()})
            log(a.state, {'event': 'train', 'round': r, 'J': objective(rows), 'n': len(rows)})
            st.update(name='optimize')
        elif name == 'optimize':
            batch = jload(P(rd, 'train_batch.json'))
            rows = jload(P(rd, 'train_rows.json'))
            inner = jload(P(rd, 'train_inner.json'))
            wk = collections.Counter(ctx.week_of(ctx.items[k].T) for k in batch).most_common(1)[0][0]
            pt = ctx.portraits([wk], guide['version'], guide['items'])
            preds = {k: [{'inner': v}] for k, v in inner.items()}
            prompt = OPT4.format(max_guide=MAX_GUIDE, guide='\n'.join(f'{i + 1}. {x}' for i, x in enumerate(guide['items'])),
                                 persona=pt[int(wk)], digest=fit3.digest3(ctx, rows, preds, batch), stats=stats(rows))
            res = ctx._cached({f'opt__r{r:02d}': prompt}, 'optimizer')
            if f'opt__r{r:02d}' not in res:
                return pending(ctx, f'第 {r} 轮优化器')
            try:
                prop = json.loads(re.search(r'\{.*\}', res[f'opt__r{r:02d}'], re.S).group(0))
            except Exception:
                prop = {}
            new, ok, bad = check_guide_edits(ctx, prop.get('edits'), guide['items'], batch)
            cand = dict(version=guide['version'] + 1, items=new)
            jsave(P(rd, 'proposal.json'), dict(diagnosis=prop.get('diagnosis'), accepted_by_checker=ok,
                                               rejected_by_checker=[dict(edit=e, reason=w) for e, w in bad], candidate=cand,
                                               parse_ok=bool(prop)))
            log(a.state, {'event': 'proposal', 'round': r, 'parse_ok': bool(prop), 'diagnosis': prop.get('diagnosis'),
                          'edits': [e.get('text') or e.get('op') for e in ok], 'rejected': [w for _, w in bad]})
            if not ok:
                log(a.state, {'event': 'round_end', 'round': r, 'result': 'no_valid_edit'})
                st.update(round=r + 1, name='train')
            else:
                st.update(name='val_cand')
        elif name == 'val_cand':
            cand = jload(P(rd, 'proposal.json'))['candidate']
            rows, _ = eval_weekly(ctx, f'val_r{r:02d}_cand', cfg['val'], cand['version'], cand['items'])
            if rows is None:
                return pending(ctx, f'第 {r} 轮候选要点验证')
            base = jload(P(a.state, 'val_current.json'))
            gain, pwin, npair = paired_gain(base, rows, seed=r)
            thr = max(fit2.MIN_GAIN, fit2.NOISE_K * cfg['noise']['se'])
            accept = pwin >= fit2.ACCEPT_P and gain >= thr
            if accept:
                guide = cand
                jsave(P(a.state, 'guide.json'), guide)
                jsave(P(a.state, f'guide_v{cand["version"]}.json'), guide)
                fresh, _ = eval_weekly(ctx, f'val_r{r:02d}_refresh', cfg['val'], guide['version'], guide['items'])
                if fresh is None:
                    return pending(ctx, f'第 {r} 轮采纳后重测')
                jsave(P(a.state, 'val_current.json'), fresh)
            log(a.state, {'event': 'decision', 'round': r, 'accepted': accept, 'val_gain': round(gain, 4), 'p_improve': pwin,
                          'threshold': round(thr, 4), 'cand': summ(ctx, rows), 'base': summ(ctx, base), 'guide_version': guide['version']})
            st.update(round=r + 1, name='train')
        elif name == 'test':
            out = {}
            arms = [('weekly_final', lambda t: eval_weekly(ctx, t, cfg['test'], guide['version'], guide['items'])),
                    ('weekly_final_sr', lambda t: eval_weekly(ctx, t, cfg['test'], guide['version'], guide['items'], with_sr=True)),
                    ('no_persona', lambda t: fit3.run_eval(ctx, t, cfg['test'], None)),
                    ('control', lambda t: fit3.run_eval(ctx, t, cfg['test'], None, 'control_generic'))]
            if v3p:
                arms.insert(2, ('static_v3', lambda t: fit3.run_eval(ctx, t, cfg['test'], v3p)))
            for tag, fn in arms:
                rows, _ = fn(f'test_{tag}')
                if rows is None:
                    return pending(ctx, f'测试集（{tag}）')
                out[tag] = rows
            rep = {tag: dict(all=summ(ctx, rows), clean=summ(ctx, rows, False), interrupted=summ(ctx, rows, True))
                   for tag, rows in out.items()}
            pairs = [('weekly_final', 'no_persona'), ('weekly_final_sr', 'weekly_final'), ('weekly_final', 'control')]
            if v3p:
                pairs.append(('weekly_final', 'static_v3'))
            for x, y in pairs:
                g, pw, n = paired_gain(out[y], out[x])
                rep[f'{x}_vs_{y}'] = dict(gain=g, p_improve=pw, n=n)
            rep['guide_version'] = guide['version']
            jsave(P(a.state, 'test_report.json'), rep)
            log(a.state, {'event': 'test', 'report': rep})
            st.update(name='done')
        elif name == 'done':
            jsave(P(a.state, 'config.json'), cfg)
            print(json.dumps(jload(P(a.state, 'test_report.json')), ensure_ascii=False, indent=1))
            return
        jsave(P(a.state, 'config.json'), cfg)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['init', 'step', 'status'])
    ap.add_argument('--db'); ap.add_argument('--config'); ap.add_argument('--state', required=True)
    ap.add_argument('--claims'); ap.add_argument('--m1-scripts', default='/mnt/project-files/relic/code/m1/scripts')
    ap.add_argument('--annotations', default='/mnt/project-files/relic/annotations/dyad_turns_v2.jsonl')
    ap.add_argument('--backend', default='queue')
    ap.add_argument('--train-batch', type=int, default=TRAIN_BATCH); ap.add_argument('--n-val', type=int, default=90)
    ap.add_argument('--n-test', type=int, default=30); ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    {'init': cmd_init, 'step': cmd_step, 'status': fit2.cmd_status}[a.cmd](a)
