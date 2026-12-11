"""Native multi-turn arm (user idea): the pre-T chat goes into the API as real turns, P = user, her = assistant,
so the model continues "its own" past outputs instead of being told to imitate. Portrait + KB facts as a system
note right before P's last burst. Output = free text burst. Stance comes from a separate classifier over the
3 samples; p(reply) fixed at 0.97 (this format cannot express 'no reply')."""
import json, os, re, time, urllib.request, collections, datetime as dt, zoneinfo
from concurrent.futures import ThreadPoolExecutor
from . import packer, prompts, fit2, fit3
from .data import fmt_local

URL = 'https://api.deepseek.com/chat/completions'
USAGE = collections.Counter()
TZ = zoneinfo.ZoneInfo('Asia/Hong_Kong')
SYS = ('你就是下面聊天记录里的“你”（assistant 那一方），正在用手机跟 P 私聊。记录里 assistant 的每一条都是你以前亲手发出去的消息。'
       '接下来照你平时的样子回 P：可以连发几条（每条一行），可以只发一个问号、一个表情或一两个字，也可以说很长。'
       '只输出你要发出去的消息本身，不要旁白、不要动作或心理描写、不要括号说明、不要时间戳。')


def _txt(m):
    if m.kind == 'reaction':
        return m.text or '[点了表情回应]'
    if m.text:
        return m.text[:400]
    return '[图片/表情/语音]'


def messages_for(ctx, it, n_msgs, persona, kb_text):
    hist = [m for m in packer.history(ctx.d, it.T) if m.kind != 'system'][-n_msgs:]
    assert all(m.ts <= it.T for m in hist)
    turns, prev_ts = [], None
    for m in hist:
        role = 'user' if m.p == 'P' else 'assistant'
        line = _txt(m)
        if role == 'user' and (prev_ts is None or m.ts - prev_ts >= 1800):
            line = f'（{fmt_local(m.ts, "Asia/Hong_Kong")[5:16]}）' + line
        if turns and turns[-1]['role'] == role:
            turns[-1]['content'] += '\n' + line
        else:
            turns.append({'role': role, 'content': line})
        prev_ts = m.ts
    while turns and turns[0]['role'] != 'user':
        turns.pop(0)
    assert turns and turns[-1]['role'] == 'user', 'window must end with P'
    note = (f'【只有你自己知道的背景，P 看不到这段】现在是你那边 {fmt_local(it.T, "Asia/Hong_Kong")}。\n'
            f'=== 你的小传 ===\n{persona}\n\n=== 你知道的事 ===\n{kb_text}')
    return [{'role': 'system', 'content': SYS}] + turns[:-1] + [{'role': 'system', 'content': note}, turns[-1]]


def kb_text(ctx, T):
    her = lambda t: re.sub(r'(?<![A-Za-z])H(?![A-Za-z])', '你', t).replace('她', '你')
    cl = [c for c in ctx.kb.snapshot(T) if c.valid_to is None or c.valid_to > T]
    return '\n'.join(f'- {her(c.text)}' for c in cl)


def call(msgs, key, temperature=0.7, max_tokens=500, retries=4):
    model = os.environ.get('NATIVE_MODEL', 'deepseek-chat')
    if model == 'deepseek-reasoner':
        max_tokens = 8000
    body = json.dumps({'model': model, 'messages': msgs, 'temperature': temperature, 'max_tokens': max_tokens}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, body, {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
            with urllib.request.urlopen(req, timeout=600) as r:
                out = json.loads(r.read())
            u = out.get('usage', {})
            USAGE['calls'] += 1
            USAGE['hit'] += u.get('prompt_cache_hit_tokens', 0)
            USAGE['miss'] += u.get('prompt_cache_miss_tokens', 0)
            USAGE['out'] += u.get('completion_tokens', 0)
            return out['choices'][0]['message']['content'] or ''
        except Exception as e:  # noqa
            if i == retries - 1:
                print('[native] failed', type(e).__name__, getattr(e, 'code', ''))
                return ''
            time.sleep(3 * 2 ** i)


CLS = """下面每个条目是一段私聊的上下文末尾，以及“她”可能的三条回复（A/B/C）。给每条回复标反应档位（只选一个）。
档位定义：
{tier_def}
只输出 JSON 数组：[{{"item": "条目id", "A": "档位", "B": "档位", "C": "档位"}}]

{items}
"""


def run_arm(ctx, tag, ids, n_msgs, persona_for, ns=3, workers=16):
    key = os.environ['DEEPSEEK_API_KEY']
    out_dir = fit2.P(ctx.state, 'outputs')
    jobs = []
    for k in sorted(ids, key=lambda k: ctx.items[k].T):
        it = ctx.items[k]
        msgs = None
        for j in range(ns):
            f = os.path.join(out_dir, f'native__{tag}__s{j}__{k}.txt')
            if not os.path.exists(f):
                msgs = msgs or messages_for(ctx, it, n_msgs, persona_for(k), kb_text(ctx, it.T))
                jobs.append((f, msgs))
    def work(x):
        f, msgs = x
        t = call(msgs, key)
        if t:
            open(f, 'w', encoding='utf-8').write(t)
    # sample 0 first, then the rest: later samples hit DeepSeek's prefix cache (~10x cheaper)
    for phase in (lambda f: '__s0__' in f, lambda f: '__s0__' not in f):
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(work, [j for j in jobs if phase(j[0])]))
    samples = {}
    for k in ids:
        ss = []
        for j in range(ns):
            f = os.path.join(out_dir, f'native__{tag}__s{j}__{k}.txt')
            ss.append(open(f, encoding='utf-8').read().strip() if os.path.exists(f) else None)
        samples[k] = ss
    # stance classifier over the 3 samples
    blocks, cls_jobs = [], {}
    ks = [k for k in ids if all(samples[k])]
    for b in range(0, len(ks), 6):
        items = []
        for k in ks[b:b + 6]:
            an = ctx.ans[k]
            clean = lambda s: ' / '.join(x.strip() for x in s.splitlines() if x.strip())[:300]
            items.append('\n'.join([f'### 条目 {k}', *an['context'][-6:], *(f'{L}. {clean(s)}' for L, s in zip('ABC', samples[k]))]))
        cls_jobs[f'cls__{tag}__b{b // 6:02d}'] = CLS.format(tier_def=prompts.TIER_DEF, items='\n\n'.join(items))
    res = ctx._cached(cls_jobs, 'judge')
    lab = {}
    for txt in res.values():
        try:
            for r in json.loads(re.search(r'\[.*\]', txt, re.S).group(0)):
                lab[r.get('item')] = [r.get(L) for L in 'ABC']
        except Exception:
            pass
    preds = {}
    for k in ks:
        tiers = [t for t in lab.get(k, []) if t in prompts.TIERS]
        cnt = collections.Counter(tiers)
        dist = {t: (cnt[t] + 0.3) / (len(tiers) + 1.5) for t in prompts.TIERS}
        preds[k] = [dict(p_reply_24h=0.97, reaction=dist,
                         examples=[{'text': ' / '.join(x.strip() for x in s.splitlines() if x.strip()), 'p': 1}]) for s in samples[k]]
    judged, _ = ctx.judge(tag, preds)
    return ctx.item_scores(preds, judged), samples
