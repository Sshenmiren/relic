"""Build the point-in-time packet for one item and one variant.

The packet is the ONLY thing the isolated predictor sees. It never mentions this project, the user's
hopes, labels marked 待确认, or anything stamped after T. assert_point_in_time() re-checks every piece.
"""
import bisect, collections, datetime as dt, random, re, statistics
from .data import SKIP, fmt_local
from .kb import Claim, Mem

RECENT_N = 40
STYLE_DAYS = 60
TRAD = set('們這個說會來時還對嗎麼點樣嘅咗冇係唔喺佢哋啲嚟咁邊乜嘢睇講噉囉喎咩㗎啱')
YUE = ['嘅', '咗', '冇', '係', '唔', '喺', '佢', '哋', '啲', '嚟', '咁', '乜', '嘢', '睇', '囉', '喎', '咩', '㗎', '啱', '呀', '啦', 'la', 'lor', 'ga']
LAUGH = re.compile(r'(哈{2,}|h{3,}|笑死|lol|lmao|😂|🤣)', re.I)
EMOJI = re.compile('[\U0001F300-\U0001FAFF☀-➿]')

VARIANTS = {
    'full':            dict(identity=1, style=1, relationship=1, memory=1, recent=1, generic=0),   # whole KB snapshot
    # comparison arms: her own questionnaire (has its own known_at, isolated like everything else) vs behavior
    'self_only':       dict(identity=0, style=0, relationship=0, memory=0, recent=1, generic=0, self_report=1),
    'behavior_only':   dict(identity=1, style=1, relationship=1, memory=0, recent=1, generic=0),
    'kb25':            dict(identity=1, style=1, relationship=1, memory=1, recent=1, generic=0, kb_cap=25),
    'no_memory':       dict(identity=1, style=1, relationship=1, memory=0, recent=1, generic=0),
    'no_style':        dict(identity=1, style=0, relationship=1, memory=1, recent=1, generic=0),
    'no_relationship': dict(identity=1, style=1, relationship=0, memory=1, recent=1, generic=0),
    'recent_only':     dict(identity=0, style=0, relationship=0, memory=0, recent=1, generic=0),
    'control_generic': dict(identity=0, style=0, relationship=0, memory=0, recent=0, generic=1),
}


class LeakError(AssertionError):
    pass


def _who(m):
    return '她' if m.p == 'H' else 'P'


def _line(m, tz_h, tz_p):
    t = fmt_local(m.ts, tz_h)[5:]
    txt = m.text if m.kind == 'text' or m.text else f'[{m.kind}]'
    if m.kind in ('media', 'image', 'video', 'voice', 'emoji', 'file', 'share') and not m.text:
        txt = '[图片/表情/语音]'
    return f"[{t} 她的时间 | {m.platform}] {_who(m)}: {txt[:300]}"


def history(dyad, T):
    k = bisect.bisect_right([m.ts for m in dyad.msgs], T)
    return dyad.msgs[:k]


def style_card(hist, T, recent_start):
    hs = [m for m in hist if m.p == 'H' and m.kind not in SKIP and m.ts >= T - STYLE_DAYS * 86400]
    txt = [m.text for m in hs if m.text]
    if len(txt) < 20:
        return None, []
    lens = [len(t) for t in txt]
    joined = ''.join(txt)
    nchar = max(1, len(joined))
    yue = collections.Counter()
    for t in txt:
        for p in YUE:
            if p in t:
                yue[p] += 1
    # burst size: consecutive H messages
    bursts, cur = [], 0
    for m in hist[-3000:]:
        if m.kind in SKIP:
            continue
        if m.p == 'H':
            cur += 1
        elif cur:
            bursts.append(cur); cur = 0
    media = sum(1 for m in hs if m.kind != 'text' and not m.text) / max(1, len(hs))
    lines = [
        f"近{STYLE_DAYS}天她发了 {len(hs)} 条；每条中位 {statistics.median(lens):.0f} 字，75分位 {sorted(lens)[len(lens)*3//4]} 字",
        f"一次连发条数中位 {statistics.median(bursts) if bursts else 1:.0f}，90分位 {sorted(bursts)[len(bursts)*9//10] if bursts else 1}",
        f"含繁体/粤语字的消息比例 {sum(1 for t in txt if any(ch in TRAD for ch in t))/len(txt):.0%}；常用粤语/语气词（出现条数）: " + '、'.join(f'{k}×{v}' for k, v in yue.most_common(8)),
        f"含笑声词的比例 {sum(1 for t in txt if LAUGH.search(t))/len(txt):.0%}；含 emoji 比例 {sum(1 for t in txt if EMOJI.search(t))/len(txt):.0%}；纯图片/表情/语音 {media:.0%}",
        f"英文/字母为主的消息比例 {sum(1 for t in txt if len(re.findall('[A-Za-z]', t)) > len(t)/2)/len(txt):.0%}",
    ]
    rng = random.Random(int(T))
    pool = [m for m in hs if m.text and m.ts < recent_start and 2 <= len(m.text) <= 60]
    samples = rng.sample(pool, min(10, len(pool)))
    return lines, sorted(samples, key=lambda m: m.ts)


def relationship_card(hist, T):
    """Neutral, script-computed dyad state (no romance labels)."""
    def window(a, b):
        ms = [m for m in hist if a <= m.ts < b and m.kind not in SKIP]
        h = [m for m in ms if m.p == 'H']
        days = max(1e-9, (b - a) / 86400)
        # initiations: first message after >=2h of nothing
        init = collections.Counter()
        for x, y in zip(ms, ms[1:]):
            if y.ts - x.ts >= 7200:
                init[y.p] += 1
        lat = []
        for x, y in zip(ms, ms[1:]):
            if x.p == 'P' and y.p == 'H' and y.ts - x.ts < 6 * 3600:
                lat.append(y.ts - x.ts)
        return dict(n=len(ms), per_day=len(ms) / days, h_share=len(h) / max(1, len(ms)),
                    h_init=init['H'], p_init=init['P'],
                    h_lat_med=statistics.median(lat) / 60 if lat else None,
                    h_len=statistics.median([len(m.text) for m in h if m.text]) if any(m.text for m in h) else None)
    a = window(T - 7 * 86400, T)
    b = window(T - 37 * 86400, T - 7 * 86400)
    first = hist[0].ts if hist else T

    def f(x, nd=1):
        return '—' if x is None else f'{x:.{nd}f}'
    lines = [
        f"有记录以来 {int((T - first)/86400)} 天",
        f"近7天：日均 {f(a['per_day'])} 条，她占 {a['h_share']:.0%}，冷启动（隔≥2小时后先开口）她 {a['h_init']} 次 / P {a['p_init']} 次，她回P中位 {f(a['h_lat_med'])} 分钟，她每条中位 {f(a['h_len'],0)} 字",
        f"之前30天：日均 {f(b['per_day'])} 条，她占 {b['h_share']:.0%}，冷启动她 {b['h_init']} 次 / P {b['p_init']} 次，她回P中位 {f(b['h_lat_med'])} 分钟，她每条中位 {f(b['h_len'],0)} 字",
    ]
    hm = [m.ts for m in hist if m.p == 'H' and m.kind not in SKIP]
    if hm:
        lines.append(f"她上一条消息在 {(T - hm[-1])/3600:.1f} 小时前")
    return lines


def build(dyad, kb, item, variant, tz_h=None, tz_p='America/Los_Angeles', rules=None, recent_n=None):
    V = VARIANTS[variant]
    T = item.T
    RN = recent_n or RECENT_N
    tz_h = tz_h or dyad.people['persons']['H']['tz']
    hist = history(dyad, T)
    sections, used_ts, used_claims, meta_rules = [], [], [], []
    p_now_tz = dyad.tz_profile('P').tz_at(T)
    now = f"现在是她那边 {fmt_local(T, tz_h)}（{tz_h}），P 那边 {fmt_local(T, p_now_tz)}（{p_now_tz}）。"
    if V['generic']:
        sections.append(('情境', '两个年轻人在用即时通讯软件私聊。你对“她”一无所知，按一个普通人来推演。' + now))
        lines = [f"P: {m.text[:300] or '[图片/表情]'}" for m in item.p_turn]
        used_ts += [m.ts for m in item.p_turn]
        sections.append(('P 刚发的消息（发完后 P 不再说话）', '\n'.join(lines)))
        return _render(sections), dict(T=T, ts=used_ts, claims=used_claims)
    sections.append(('现在', now))
    recent = [m for m in hist if m.kind not in ('system',)][-RN:]
    recent_start = recent[0].ts if recent else T
    if V['identity']:
        q0 = ' '.join(m.text for m in item.p_turn) + ' ' + ' '.join(m.text for m in recent[-6:])
        cl = kb.select(T, q0, V['kb_cap']) if (V.get('kb_cap') and hasattr(kb, 'select')) else kb.snapshot(T)
        used_claims += cl
        cur = [c for c in cl if c.valid_to is None or c.valid_to > T]
        old = [c for c in cl if c.valid_to is not None and c.valid_to <= T]
        her = lambda t: re.sub(r'(?<![A-Za-z])H(?![A-Za-z])', '她', t)
        txt = '\n'.join(f"- {her(c.text)}（置信 {c.confidence}" + (f"，{fmt_local(c.known_at, tz_h)[:10]} 得知" if c.source != 'config' else '') + '）' for c in cur)
        if old:
            txt += '\n已经不成立的旧情况：\n' + '\n'.join(f"- {her(c.text)}（到 {fmt_local(c.valid_to, tz_h)[:10]} 为止）" for c in old)
        sections.append(('已知背景', txt or '（无）'))
    if V['relationship']:
        sections.append(('两人最近的互动数据（脚本统计）', '\n'.join('- ' + x for x in relationship_card(hist, T))))
    if V['style']:
        lines, samples = style_card(hist, T, recent_start)
        if lines:
            used_ts += [m.ts for m in samples]
            sections.append(('她的说话习惯（脚本统计）', '\n'.join('- ' + x for x in lines) +
                             '\n她以前说过的原话（随机抽样，用来体会口吻）：\n' + '\n'.join(f'  「{m.text}」' for m in samples)))
    if V['memory']:
        q = ' '.join(m.text for m in item.p_turn) + ' ' + ' '.join(m.text for m in recent[-4:])
        mems = kb.retrieve(T, q, k=6, exclude_after=recent_start - 1)
        used_ts += [m.ts for m in mems]
        if mems:
            sections.append(('跟现在话题相关的旧聊天片段（检索得到）', '\n\n'.join(
                f"（{int((T - m.ts)/86400)} 天前）\n{m.text}" for m in mems)))
    if V.get('self_report') and hasattr(kb, 'self_reports'):
        sr = kb.self_reports(T)
        used_ts += [kb._ts(c['known_at']) for c in sr]
        if sr:
            sections.append(('她自己填的问卷（自我描述，不一定和她实际做法一致）', '\n'.join(f"- {c['text']}" for c in sr)))
    if rules and not V['generic']:
        vis = [r for r in rules if r.get('status', 'active') == 'active' and r['learned_until'] <= T]
        if vis:
            used_rules = vis
            sections.append(('关于她的经验规则（从更早的对话里总结，是倾向不是铁律）', '\n'.join(f"- {r['text']}" for r in vis)))
            meta_rules.extend(vis)
    if V['recent']:
        used_ts += [m.ts for m in recent]
        out, prev = [], None
        for m in recent:
            if prev is not None and m.ts - prev >= 3600:
                out.append(f"—— 中间 {(m.ts - prev)/3600:.1f} 小时没有消息 ——")
            out.append(_line(m, tz_h, p_now_tz))
            prev = m.ts
        sections.append((f'最近的聊天（最后 {len(recent)} 条，最后一条之后 P 不再说话）', '\n'.join(out)))
    return _render(sections), dict(T=T, ts=used_ts, claims=used_claims, rules=meta_rules)


def _render(sections):
    return '\n\n'.join(f'## {h}\n{b}' for h, b in sections)


def assert_point_in_time(meta, text=None, forbidden=()):
    T = meta['T']
    bad = [t for t in meta['ts'] if t > T]
    if bad:
        raise LeakError(f'{len(bad)} message(s) after T')
    for c in meta['claims']:
        if c.known_at > T or c.valid_from > T:
            raise LeakError(f'claim {c.id} known_at/valid_from after T')
        if c.status == 'pending' or (c.source in ('user_recollection', 'user_interpretation', 'user_hope') and not c.provenance):
            raise LeakError(f'claim {c.id} not admissible')
    for r in meta.get('rules', []):
        if r['learned_until'] > T:
            raise LeakError(f"rule {r['id']} learned after T")
    if text:
        for f in forbidden:
            if f and f in text:
                raise LeakError(f'forbidden string in packet: {f!r}')
    return True
