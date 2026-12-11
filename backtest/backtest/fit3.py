"""Persona-prompt fitting loop (v3). No rule card: the model role-plays HER from a natural-language character
portrait ("人物小传") plus the point-in-time packet, and the harness reads the predicted distribution from its JSON.
The optimizer (deepseek-reasoner) rewrites the portrait from aggregated TRAIN errors.

Same anti-overfit machinery as fit2: chronological split (train < c1 <= val < c2 <= test), 3 samples per item,
90 val items, noise floor from two runs of the same portrait, gate = P(improve) >= 0.9 and gain >= 2 x null SE,
fresh re-measure after an accept, test run once.

Point-in-time: the v0 portrait is written only from data before c0 = c1 - TRAIN_DAYS; train batches only come from
[c0, c1); every portrait carries built_until (latest reply it learned from, always < c1) and the packer-side check
refuses to show a portrait to any item with T < built_until EXCEPT train items (documented within-train leak; it can
only make train errors look smaller, never touch val/test).
"""
import argparse, json, os, random, re, math, collections, datetime as dt
from . import fit2, prompts, packer
from .fit2 import P, jload, jsave, log, Ctx, paired_gain, null_se, objective, stats, pending, iid
from .data import fmt_local

TRAIN_DAYS = 30
PERSONA_MAX = 1600
TRAIN_BATCH = 40
N_SAMPLES = 3

ROLEPLAY = """下面是一份写给你的人物小传。你就是小传里的这个人。你的手机上刚收到 P 发来的消息。
先用你自己的身份和心态在心里过一遍：你此刻大概在干嘛、心情怎样、对 P 现在是什么感觉、看到这几句的第一反应。然后如实写下你接下来会怎么做。

注意：
1. 照你真实会做的来，不是陪聊，也不用表现得讨人喜欢。你平时会敷衍、晚回、不回、跳话题、阴阳怪气，就照实来。
2. 小传写的是你的倾向，不是剧本；小传和下面的材料冲突时，以材料为准。材料里没有的事当作不知道，不要编。
3. 不要搜索或打开任何其他文件，只用这里的内容。

=== 你的小传 ===
{persona}

反应档位定义（你回了的前提下）：
{tier_def}

只输出一个 JSON 对象，不要任何别的文字：
{{
  "inner": "你看到消息时心里的第一反应（一句话）",
  "p_reply_24h": 0到1，24小时内你回不回,
  "latency": {{"≤2分": p, "2-10分": p, "10-60分": p, "1-4时": p, "4-24时": p, "不回(24h)": p}},
  "reaction": {{"cold": p, "deflect": p, "alt": p, "accept": p, "warm": p}},
  "n_msgs": 你这一轮大概连发几条（整数）,
  "examples": [
    {{"text": "你最可能回的原话（多条用 / 隔开，用你平时的口吻、繁简、粤语、表情习惯）", "p": 概率, "why": "一句话"}},
    {{"text": "...", "p": ..., "why": "..."}},
    {{"text": "...", "p": ..., "why": "..."}}
  ]
}}
各组概率分别加起来等于 1。

=== 截至现在的材料（“你”就是你；最后一条之后 P 不再说话） ===
{packet}
"""

BUILDER = """下面是一段长期私聊里某个人（下文称“你”）的资料：从聊天里提取并核实过的事实，以及你在不同日子的真实聊天片段（P 说一句、你回一句）。
请写一份“人物小传”，用第二人称直接写给她本人看：通篇用“你”，比如“你是……”“你说话……”，不要出现“她”指她自己。读的人会把自己当成你，按你的方式回消息。

要求：
1. 用自然的中文段落写，像写小说人物设定，不要写成 if-else 规则清单。{max_len} 字以内。
2. 要写到：你是个什么样的人、在意什么；你怎么说话（长短、繁简/粤语、口头禅、表情、连发习惯）；
   被调侃、被追问、被关心、被夸、被要求做事、觉得尴尬或愧疚时你一般怎么反应；你和 P 的关系是怎么一路变过来的、到资料末尾是什么状态；你回消息的节奏。
3. 只写资料能支持的东西。不确定的写“似乎”“有时”。
4. 不要大段引用某一次的原话；只有她经常说的口头禅可以写进去。
5. 资料是合成剧情，反讽和互损很多，按真实意图理解，不要按字面。
6. 不要评价 P 该怎么做，不要写任何关于“预测”“项目”的字样。

=== 已核实的事实（截至 {asof}） ===
{facts}

=== 你的聊天片段（按时间抽样） ===
{samples}

只输出小传正文。
"""

OPTIMIZER = """你在改进一份“人物小传”。有个模型每次读这份小传，再读截至某一刻的聊天材料，代入“她”来预测她下一句怎么回。
下面是这一轮在【训练集】上的预测和真实回复对照（只有训练集，验证集和测试集你看不到）。你的任务：改写小传，让模型以后在**没见过的新对话**上更像她。

硬约束（脚本会检查，不满足就整轮作废）：
1. 新小传仍然是自然段落的人物描写，通篇第二人称“你”（对照里的“她”就是小传里的“你”），不能变成规则清单或针对某条消息的补丁。{max_len} 字以内。
2. 最多做 3 处实质修改。每处修改必须列出至少 3 个支持它的训练条目编号（evidence），来自至少 2 个不同的日子。
3. 不要把某次真实回复的原话抄进小传；只有她经常说的口头禅可以写。
4. 如果误差看起来是随机的、没有共同模式，就少改或不改（changes 留空）。乱改会在验证集上被打回。
5. 注意区分“模型没读懂她这个人”和“这条回复本来就没法从材料里猜到”（比如取决于她当时线下在干嘛）。后者不要硬改小传。

当前小传：
{persona}

本轮训练集对照（每条：上下文末尾、模型以她身份的心理活动、模型预测档位和首选原话、真实档位和真实回复、判官相似分 0-3）：
{digest}

整体统计：{stats}

不要搜索或打开任何其他文件。只输出一个 JSON 对象：
{{"diagnosis": "一两句话：模型理解她时最主要的偏差", "changes": [{{"what": "改了什么", "evidence": ["i1234abcd", ...]}}], "persona": "完整的新小传（不改就原样返回）"}}
"""


def to_second_person(packet):
    """Rewrite the packet so HER is "你". Only speaker labels and sections that are ABOUT her are changed;
    message contents in the chat/retrieval sections keep their own 她 (it may be a third person)."""
    out = []
    for sec in packet.split('\n\n## '):
        head = sec.split('\n', 1)[0].lstrip('# ')
        if any(head.startswith(h) for h in ('已知背景', '两人最近的互动数据', '她的说话习惯', '现在')):
            sec = sec.replace('她', '你')
        else:
            sec = re.sub(r'(^|\n)她: ', r'\1你: ', sec)
            sec = sec.replace('她的时间', '你的时间').replace('] 她: ', '] 你: ')
        out.append(sec)
    return '\n\n## '.join(out)


class Ctx3(Ctx):
    def predict(self, tag, ids, persona, variant='full', ns=1):
        """persona: dict(text, built_until) or None (= plain v2 predictor, no portrait)."""
        if persona is None or variant == 'control_generic':
            return Ctx.predict(self, tag, ids, [], variant, ns=ns)
        jobs = {}
        train = set(self.cfg['train'])
        for k in ids:
            it = self.items[k]
            if persona['built_until'] > it.T and k not in train:
                raise packer.LeakError(f'persona {persona["version"]} built until {persona["built_until"]} > T for {k}')
            text, meta = packer.build(self.d, self.kb, it, variant, rules=[])
            packer.assert_point_in_time(meta, text, fit2.FORBIDDEN)
            pr = ROLEPLAY.format(persona=persona['text'], tier_def=prompts.TIER_DEF, packet=to_second_person(text))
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
        return out, len(ids)


def run_eval(ctx, tag, ids, persona, variant='full', ns=N_SAMPLES):
    preds, n = ctx.predict(tag, ids, persona, variant, ns=ns)
    if len(preds) < n:
        return None, preds
    judged, _ = ctx.judge(tag, preds)
    rows = ctx.item_scores(preds, judged)
    if len(rows) < len([p for p in preds.values() if any(p)]) * 0.9:
        return None, preds
    return rows, preds


def her_texts_before(ctx, ts):
    return [m.text for m in ctx.d.msgs if m.p == 'H' and m.ts <= ts and m.text]


def rare_copies(ctx, text, ev_ids):
    until = max((ctx.ans[k]['reply_ts'] or ctx.ans[k]['T']) for k in ev_ids) if ev_ids else 0
    her = her_texts_before(ctx, until)
    compact = re.sub(r'\s', '', text)
    bad = set()
    for k in ev_ids:
        real = re.sub(r'\s', '', ''.join(ctx.ans[k]['reply']))
        for i in range(len(compact) - 3):
            g = compact[i:i + 4]
            if g in real and sum(1 for t in her if g in t) < 3:
                bad.add(g)
    return sorted(bad)


def build_v0(ctx, c0):
    tz = ctx.d.people['persons']['H']['tz']
    facts = [c for c in ctx.kb.snapshot(c0) if c.source != 'config' or c.subject == 'H']
    her = lambda t: re.sub(r'(?<![A-Za-z])H(?![A-Za-z])', '你', t).replace('她', '你')
    ftxt = '\n'.join(f'- {her(c.text)}' for c in sorted(facts, key=lambda c: c.known_at))
    msgs = [m for m in ctx.d.msgs if m.ts < c0 and m.text and m.kind not in fit2.SKIP]
    pairs = [(msgs[i - 1], m) for i, m in enumerate(msgs) if i and m.p == 'H' and msgs[i - 1].p == 'P']
    rng = random.Random(11)
    # spread over days: up to 4 pairs per day, then cap 220
    byday = collections.defaultdict(list)
    for a, b in pairs:
        byday[fmt_local(b.ts, tz)[:10]].append((a, b))
    pick = []
    for d in sorted(byday):
        pick += rng.sample(byday[d], min(4, len(byday[d])))
    if len(pick) > 220:
        pick = sorted(rng.sample(pick, 220), key=lambda x: x[1].ts)
    stxt = '\n'.join(f"[{fmt_local(b.ts, tz)[:10]}] P: {a.text[:80]} → 你: {b.text[:80]}" for a, b in pick)
    prompt = BUILDER.format(max_len=PERSONA_MAX - 100, asof=fmt_local(c0, tz)[:10], facts=ftxt, samples=stxt)
    return prompt, max(b.ts for _, b in pick)


def digest3(ctx, rows, preds, ids):
    lines = []
    for k in ids:
        if k not in rows:
            continue
        r, an = rows[k], ctx.ans[k]
        inner = ((preds.get(k) or [None])[0] or {}).get('inner', '')
        lines.append(f"【{k}】{an['T_local']} 她那边\n  上下文末尾：{' | '.join(an['context'][-4:])}\n"
                     f"  模型心理：{str(inner)[:60]}\n"
                     f"  模型：{r['pred_tier']}「{r['pred_text'][:80]}」 p(回)={r['p_reply']:.2f}\n"
                     f"  真实：{r['real']}「{' / '.join(an['reply'])[:80]}」  相似分 {r['sim']:.0f}")
    return '\n'.join(lines)


def cmd_init(a):
    fit2.cmd_init(a)
    cfg = jload(P(a.state, 'config.json'))
    c1 = cfg['cuts'][0]
    c0 = c1 - TRAIN_DAYS * 86400
    ans = jload(P(a.state, 'answers.json'))
    cfg['train'] = [k for k in cfg['train'] if ans[k]['T'] >= c0]
    cfg['c0'] = c0
    cfg['stage'] = {'round': 0, 'name': 'build_v0'}
    jsave(P(a.state, 'config.json'), cfg)
    print('train pool restricted to last', TRAIN_DAYS, 'days:', len(cfg['train']))


def cmd_step(a):
    ctx = Ctx3(a)
    cfg, st = ctx.cfg, ctx.cfg['stage']
    persona = jload(P(a.state, 'persona.json'))
    while True:
        r, name = st['round'], st['name']
        rd = P(a.state, 'rounds', f'r{r:02d}')
        if name == 'build_v0':
            prompt, until = build_v0(ctx, cfg['c0'])
            res = ctx._cached({'build__v0': prompt}, 'optimizer')
            txt = res['build__v0'].strip()
            if not txt:
                return pending(ctx, '初版小传')
            persona = dict(version=0, text=txt[:PERSONA_MAX], built_until=until)
            jsave(P(a.state, 'persona.json'), persona)
            jsave(P(a.state, 'persona_v0.json'), persona)
            log(a.state, {'event': 'persona_v0', 'chars': len(txt), 'built_until': fmt_local(until, 'Asia/Hong_Kong')})
            st.update(name='baseline_val')
        elif name == 'baseline_val':
            runs = []
            for t in ('null_a', 'null_b'):
                rows, _ = run_eval(ctx, f'val_{t}', cfg['val'], persona)
                if rows is None:
                    return pending(ctx, f'噪声地板 {t}')
                runs.append(rows)
            g, pw, npair = paired_gain(runs[0], runs[1])
            se = null_se(runs[0], runs[1])
            cfg['noise'] = dict(null_gain=g, null_p=pw, se=se, n=npair)
            jsave(P(a.state, 'val_current.json'), runs[0])
            nop, _ = run_eval(ctx, 'val_nopersona', cfg['val'], None)
            g2, pw2, _ = paired_gain(nop, runs[0]) if nop else (None, None, None)
            log(a.state, {'event': 'noise_floor', 'null_gain': round(g, 4), 'null_p_improve': pw, 'se': round(se, 4),
                          'threshold': round(max(fit2.MIN_GAIN, fit2.NOISE_K * se), 4), 'J_v0': objective(runs[0]),
                          'J_nopersona': objective(nop) if nop else None, 'v0_vs_nopersona_gain': g2, 'v0_vs_nopersona_p': pw2})
            st.update(name='train')
        elif name == 'train':
            if r >= cfg['rounds']:
                st.update(name='test'); continue
            batch = sorted(random.Random(cfg['seed'] * 1000 + r).sample(cfg['train'], min(TRAIN_BATCH, len(cfg['train']))))
            jsave(P(rd, 'train_batch.json'), batch)
            rows, preds = run_eval(ctx, f'train_r{r:02d}_v{persona["version"]}', batch, persona, ns=1)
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
            preds = {k: [{'inner': v}] for k, v in inner.items()}
            prompt = OPTIMIZER.format(max_len=PERSONA_MAX - 100, persona=persona['text'],
                                      digest=digest3(ctx, rows, preds, batch), stats=stats(rows))
            res = ctx._cached({f'opt__r{r:02d}': prompt}, 'optimizer')
            try:
                prop = json.loads(re.search(r'\{.*\}', res[f'opt__r{r:02d}'], re.S).group(0))
            except Exception:
                prop = {}
            new = (prop.get('persona') or '').strip()
            changes = prop.get('changes') or []
            reasons = []
            bs = set(batch)
            ev_all = []
            for c in changes[:3]:
                ev = [k for k in c.get('evidence', []) if k in bs]
                days = {ctx.ans[k]['T_local'][:10] for k in ev}
                if len(ev) < 3 or len(days) < 2:
                    reasons.append(f"改动「{str(c.get('what'))[:30]}」证据 {len(ev)} 条/{len(days)} 天")
                ev_all += ev
            if len(changes) > 3:
                reasons.append(f'改动 {len(changes)} 处 > 3')
            if not new or new == persona['text'] or not changes:
                reasons.append('没有改动')
            if len(new) > PERSONA_MAX:
                reasons.append(f'太长 {len(new)} 字')
            cp = rare_copies(ctx, new, [k for k in batch if k in rows]) if new else []
            if cp:
                reasons.append(f'抄了原话 {cp[:3]}')
            until = max([persona['built_until']] + [(ctx.ans[k]['reply_ts'] or ctx.ans[k]['T']) for k in batch])
            cand = dict(version=persona['version'] + 1, text=new, built_until=until)
            jsave(P(rd, 'proposal.json'), dict(diagnosis=prop.get('diagnosis'), changes=changes, rejected=reasons, candidate=cand))
            log(a.state, {'event': 'proposal', 'round': r, 'diagnosis': prop.get('diagnosis'),
                          'changes': [c.get('what') for c in changes], 'rejected': reasons})
            if reasons:
                log(a.state, {'event': 'round_end', 'round': r, 'result': 'invalid_proposal'})
                st.update(round=r + 1, name='train')
            else:
                st.update(name='val_cand')
        elif name == 'val_cand':
            cand = jload(P(rd, 'proposal.json'))['candidate']
            rows, _ = run_eval(ctx, f'val_r{r:02d}_cand', cfg['val'], cand)
            if rows is None:
                return pending(ctx, f'第 {r} 轮候选小传验证')
            base = jload(P(a.state, 'val_current.json'))
            gain, pwin, npair = paired_gain(base, rows, seed=r)
            thr = max(fit2.MIN_GAIN, fit2.NOISE_K * cfg['noise']['se'])
            accept = pwin >= fit2.ACCEPT_P and gain >= thr
            if accept:
                persona = cand
                jsave(P(a.state, 'persona.json'), persona)
                jsave(P(a.state, f'persona_v{cand["version"]}.json'), persona)
                fresh, _ = run_eval(ctx, f'val_r{r:02d}_refresh', cfg['val'], persona)
                if fresh is None:
                    return pending(ctx, f'第 {r} 轮采纳后重测')
                jsave(P(a.state, 'val_current.json'), fresh)
            log(a.state, {'event': 'decision', 'round': r, 'accepted': accept, 'val_gain': round(gain, 4), 'p_improve': pwin,
                          'threshold': round(thr, 4), 'J_cand': objective(rows), 'J_base': objective(base), 'persona_version': persona['version']})
            st.update(round=r + 1, name='train')
        elif name == 'test':
            v0 = jload(P(a.state, 'persona_v0.json'))
            out = {}
            for tag, pe, var in (('final_persona', persona, 'full'), ('v0_persona', v0, 'full'),
                                 ('no_persona', None, 'full'), ('control', None, 'control_generic')):
                if tag == 'v0_persona' and persona['version'] == 0:
                    out[tag] = out['final_persona']; continue
                rows, _ = run_eval(ctx, f'test_{tag}', cfg['test'], pe, var)
                if rows is None:
                    return pending(ctx, f'测试集（{tag}）')
                out[tag] = rows
            def summ(rows):
                n = max(1, len(rows))
                return dict(J=objective(rows), n=len(rows), sim=sum(x['sim'] for x in rows.values()) / n,
                            tier_hit=sum(1 for x in rows.values() if x['pred_tier'] == x['real']) / n,
                            discrim=sum(x['discrim'] for x in rows.values()) / n,
                            p_reply_bias=sum(x['p_reply'] - (x['real'] != 'none') for x in rows.values()) / n)
            rep = {tag: summ(rows) for tag, rows in out.items()}
            for a_, b_ in (('final_persona', 'no_persona'), ('final_persona', 'v0_persona'), ('v0_persona', 'no_persona'),
                           ('no_persona', 'control'), ('final_persona', 'control')):
                g, pw, n = paired_gain(out[b_], out[a_])
                rep[f'{a_}_vs_{b_}'] = dict(gain=g, p_improve=pw, n=n)
            rep['persona_version'] = persona['version']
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
    ap.add_argument('--backend', default='queue')
    ap.add_argument('--train-batch', type=int, default=TRAIN_BATCH); ap.add_argument('--n-val', type=int, default=90)
    ap.add_argument('--n-test', type=int, default=30); ap.add_argument('--rounds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    {'init': cmd_init, 'step': cmd_step, 'status': fit2.cmd_status}[a.cmd](a)
