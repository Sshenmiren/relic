"""隔离推演会话引擎。

一局 = 选一个截止时刻 T（剧情里的某个时间点）。之后：
  - 模型只看得到 T 之前的聊天和 known_at <= T 的断言（复用回测的打包器和泄漏检查）
  - 你以 P 的身份发消息，时钟由脚本推进
  - “她回不回、多久回”由统计模型给（只用 T 之前的数据拟合），“回什么”由隔离的大模型给
  - 本局新增的消息只存在内存里，关掉/重开就没了
"""
import bisect, copy, json, math, os, random, re, sys, datetime as dt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'vendor'))

from backtest.data import load, fmt_local, SKIP, Msg, T as M0          # noqa: E402
from backtest.items import Item, BUCKET_NAMES, NR_HORIZON              # noqa: E402
from backtest.kb import M1KB, StubKB                                     # noqa: E402
from backtest import packer, prompts                                     # noqa: E402
from sandbox import persona as persona_mod                                # noqa: E402
from sandbox import native as native_mod                                  # noqa: E402
from backtest.latency import (SleepAt, Anchors, StatModel, weighted_km, mix, compress,   # noqa: E402
                              wall_from_awake, bucket_probs, quantile_wall, ctx_class, INF, DAY, BLEND_K)

# 打包成 exe 时，data/ 和 keys.env 放在 exe 旁边；也可以用环境变量 RELIC_DATA 指到别处
HOME = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else ROOT
DATA = os.environ.get('RELIC_DATA') or os.path.join(HOME, 'data')
FORBIDDEN = ['RELIC', 'relic', '回测', 'backtest', 'dyad', '用户希望', '讨好', '模拟', '沙盒', 'sandbox']

SYSTEM_PERSONA = "只输出要求的 JSON，不要任何别的文字。"
SYSTEM = ("你是一个行为预测器，只根据用户消息里给的材料做推断。"
          "不要扮演任何人，不要安慰或讨好任何人，不要给建议。只输出要求的 JSON。")

# 交互版在回测提示词后面加一句：P 刚发的是最后几条
PREDICTOR = prompts.PREDICTOR


def iso(ts):
    return dt.datetime.fromtimestamp(ts, dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')


def parse_local(s, tz):
    """'2026-09-01 22:30' 按 tz 当地时间解析 -> epoch"""
    d = dt.datetime.fromisoformat(s.strip().replace('T', ' '))
    if d.tzinfo is None:
        d = d.replace(tzinfo=M0.ZoneInfo(tz))
    return d.timestamp()


class PinnedStat(StatModel):
    """统计时延模型，训练数据钉死在截止时刻：只用 cutoff 之前的锚点，结果在 cutoff 之后才知道的一律按删失处理。"""

    def __init__(self, anchors, sleep, cutoff):
        super().__init__(anchors, sleep, use_sleep=True, use_class=True)
        self.cutoff = cutoff

    def _curves(self, T):
        ds = self.cutoff
        if 'c' in self.cache:
            return self.cache['c']
        k = bisect.bisect_left(self.A.ts, ds)
        by = {'all': []}
        for r in self.A.rows[:k]:
            if r['excluded']:
                continue
            if r['stop_full'] <= ds and (r['event_ts'] is not None or r['cens_ts'] is not None):
                dur, ev = r['dur_full'], r['event_ts'] is not None
            else:
                dur, ev = self.A._awake(r['ts'], ds, r['prof'], r['last_h']), False
            w = 0.5 ** ((ds - r['ts']) / (self.hl * DAY)) if self.hl else 1.0
            by['all'].append((dur, ev, w))
            by.setdefault(r['cls'], []).append((dur, ev, w))
            if r['cls'] != 'hot':
                by.setdefault('not_hot', []).append((dur, ev, w))
        curves = {c: (weighted_km(o), sum(x[2] for x in o)) for c, o in by.items()}
        self.cache['c'] = curves
        return curves

    def predict_at(self, now, cls, last_h=None):
        cv = self._curves(now)
        g, ng = cv['all']
        parent = g
        if cls != 'hot' and 'not_hot' in cv:
            nh_, nnh = cv['not_hot']
            parent = mix(nh_, g, nnh / (nnh + BLEND_K))
        if cls in cv:
            c, nc = cv[cls]
            dist = mix(c, parent, nc / (nc + BLEND_K))
        else:
            dist = parent
        atoms, tail = compress(dist[0]), dist[1]
        prof = self.sleep.profile(min(now, self.cutoff))     # 作息也只用截止前的数据
        out = [(wall_from_awake(now, a, prof, last_h=last_h), m) for a, m in atoms]
        out.append((INF, tail))
        return out


class World:
    """整份数据只加载一次；每局从这里切出 T 之前的部分。"""

    def __init__(self, data_dir=DATA):
        self.data_dir = data_dir
        self.full = load(os.path.join(data_dir, 'relic_kb.db'), os.path.join(data_dir, 'config'))
        self.claims_path = os.path.join(data_dir, 'claims.jsonl')
        self.tz_h = self.full.people['persons']['H']['tz']
        self.p_turn_ends = self._turn_ends()
        self.personas = persona_mod.load_all(data_dir)

    def _turn_ends(self):
        """P 每一轮最后一条的时间（适合当截止点）"""
        ms = [m for m in self.full.msgs if m.kind not in SKIP]
        out = []
        for a, b in zip(ms, ms[1:]):
            if a.p == 'P' and b.p == 'H':
                out.append(a.ts)
        return out

    def range(self):
        return self.full.msgs[0].ts, self.full.msgs[-1].ts


class Session:
    def __init__(self, world, cutoff, with_narratives=False, seed=None, full_kb=True, mode='auto',
                 native_n=200, native_actions=False, native_samples=3):
        self.w = world
        self.cutoff = float(cutoff)
        self.with_narratives = with_narratives
        self.full_kb = full_kb
        self.native = mode == 'native'
        self.native_n, self.native_actions, self.native_samples = int(native_n), bool(native_actions), int(native_samples)
        # 画像模式：用 T 之前写好的最新一版人物小传，让模型代入她（回测里比普通预测器更准）
        self.persona = persona_mod.as_of(world.personas, self.cutoff) if mode in ('auto', 'persona', 'native') else None
        if mode == 'persona' and not self.persona:
            raise ValueError('这个截止时刻之前还没有写好的人物小传，换晚一点的 T 或者用普通模式')
        self.rng = random.Random(seed)
        past = [m for m in world.full.msgs if m.ts <= self.cutoff]
        if len(past) < 50:
            raise ValueError('截止时刻太早，之前的聊天不到 50 条')
        # 只含 T 之前数据的 dyad；之后所有统计和检索都基于它，物理上看不到未来
        self.base = copy.copy(world.full)
        self.base.msgs = past
        self.kb = M1KB(self.base, os.path.join(world.data_dir, 'config'), world.claims_path,
                       os.path.join(world.data_dir, 'm1_scripts'))
        self.kb_cut = _ClampKB(self.kb, self.cutoff)
        self.sleep = SleepAt(self.base)
        self.anchors = Anchors(self.base, self.sleep)
        self.stat = PinnedStat(self.anchors, self.sleep, self.cutoff)
        self.now = self.cutoff
        self.added = []          # 本局新增消息（只在内存里）
        self.platform = past[-1].platform
        self.n = 0
        self.last_pred = None

    # ---------- 状态 ----------
    def msgs(self):
        return self.base.msgs + self.added

    def view(self, n=40):
        out = []
        for m in self.msgs()[-n:]:
            out.append(dict(who='她' if m.p == 'H' else '我', text=m.text or f'[{m.kind}]',
                            t_her=fmt_local(m.ts, self.w.tz_h), t_me=fmt_local(m.ts, self._p_tz(m.ts)),
                            new=m.id.startswith('s:')))
        return out

    def _p_tz(self, ts):
        return self.base.tz_profile('P').tz_at(ts)

    def clock(self):
        return dict(utc=iso(self.now), her=fmt_local(self.now, self.w.tz_h), her_tz=self.w.tz_h,
                    me=fmt_local(self.now, self._p_tz(self.now)), me_tz=self._p_tz(self.now),
                    cutoff_her=fmt_local(self.cutoff, self.w.tz_h),
                    native=(f"原生对话模式，带最近 {self.native_n} 条" if self.native else ''),
                    persona=(f"人物小传 {self.persona['file']}（写于 {fmt_local(self.persona['built_until'], self.w.tz_h)[:10]} 之前的资料）"
                             if self.persona else '普通预测器（不用小传）'))

    # ---------- 动作 ----------
    def wait(self, seconds):
        self.now += max(0, float(seconds))

    def send(self, text, who='P'):
        text = text.strip()
        if not text:
            return
        self.n += 1
        self.now += 1 if who == 'P' else 0
        self.added.append(Msg(f's:{self.n}', self.now, who, 'text', text, 'session', self.platform))

    def _her_last(self):
        hs = [m.ts for m in self.msgs() if m.p == 'H' and m.kind not in SKIP]
        return hs[-1] if hs else None

    def p_turn(self):
        ms = self.msgs()
        turn = []
        for m in reversed(ms):
            if m.p != 'P':
                break
            if m.kind not in SKIP:
                turn.append(m)
        return list(reversed(turn))

    # ---------- 预测 ----------
    def packet(self):
        d = copy.copy(self.base)
        d.msgs = self.msgs()
        turn = self.p_turn()
        it = Item(idx=len(d.msgs) - 1, T=self.now, p_turn=turn or d.msgs[-1:])
        text, meta = packer.build(d, self.kb_cut, it, 'full' if self.full_kb else 'kb25')  # full = 整库
        # 泄漏检查：时间、断言状态；违禁词只查非本局输入的部分（你自己打的字不算）
        packer.assert_point_in_time(meta, None)
        static = text
        for m in self.added:
            static = static.replace(m.text[:300], '')
        packer.assert_point_in_time(meta, static, FORBIDDEN)
        if self.with_narratives:
            extra = self._narratives()
            if extra:
                text = text.replace('\n\n## 两人最近的互动数据', '\n\n## P 自己口述的背景（聊天里没有直接证据，可能有偏差）\n' + extra + '\n\n## 两人最近的互动数据', 1)
        return text

    def _narratives(self):
        out = []
        for l in open(self.w.claims_path, encoding='utf-8'):
            c = json.loads(l)
            if c.get('provenance') != 'user_recollection':
                continue
            if dt.datetime.fromisoformat(c['known_at'].replace('Z', '+00:00')).timestamp() > self.cutoff:
                continue
            out.append(f"- {c['text']}")
        return '\n'.join(out)

    def latency(self):
        last_h = self._her_last()
        turn = self.p_turn()
        anchor = turn[0].ts if turn else self.now
        cls = ctx_class(anchor - last_h if last_h else None)
        dist = self.stat.predict_at(self.now, cls, last_h=last_h)
        bp = bucket_probs(dist)
        q = lambda x: (lambda v: None if v == INF else round(v, 1))(quantile_wall(dist, x))
        return dict(cls=cls, buckets=dict(zip(BUCKET_NAMES, [round(x, 3) for x in bp])),
                    p_reply_24h=round(1 - bp[-1], 3), median_s=q(0.5), p10_s=q(0.1), p90_s=q(0.9), dist=dist)

    def predict(self, backend):
        if self.native:
            return self.predict_native(backend)
        pkt = self.packet()
        if self.persona:
            prompt = persona_mod.ROLEPLAY.format(persona=self.persona['text'], tier_def=prompts.TIER_DEF,
                                                 packet=persona_mod.to_second_person(pkt))
            raw, usage = backend.complete(SYSTEM_PERSONA, prompt)
        else:
            prompt = PREDICTOR.format(tier_def=prompts.TIER_DEF, packet=pkt)
            raw, usage = backend.complete(SYSTEM, prompt)
        pred = parse_json(raw)
        lat = self.latency()
        self.last_pred = dict(llm=pred, raw=raw if pred is None else None, stat={k: v for k, v in lat.items() if k != 'dist'},
                              usage=usage, at=self.now, packet_chars=len(pkt))
        self._dist = lat['dist']
        return self.last_pred

    # ---------- 原生多轮模式 ----------
    def native_messages(self):
        d = copy.copy(self.base)
        d.msgs = self.msgs()
        ctx = type('Ctx', (), {})()
        ctx.d, ctx.kb = d, self.kb_cut
        it = Item(idx=len(d.msgs) - 1, T=self.now, p_turn=self.p_turn())
        if not it.p_turn:
            raise ValueError('原生对话模式要以你的消息结尾：先发一句再预测')
        persona = self.persona['text'] if self.persona else '（没有）'
        msgs = native_mod.messages_for(ctx, it, self.native_n, persona, native_mod.kb_text(ctx, self.now))
        if self.native_actions:
            msgs[0] = dict(msgs[0], content=msgs[0]['content'] + native_mod.ACTION_SYS)
        # 泄漏检查：除了你本局打的字，不能出现 T 之后的聊天；违禁词同样检查
        flat = '\n'.join(m['content'] for m in msgs)
        static = flat
        for m in self.added:
            static = static.replace(m.text[:400], '')
        for f in FORBIDDEN:
            if f in static:
                raise packer.LeakError(f'forbidden string in native context: {f!r}')
        fut = {m.text for m in self.w.full.msgs if m.ts > self.cutoff and m.text and len(m.text) >= 8} - \
              {m.text for m in self.base.msgs if m.text}
        bad = [t for t in fut if t in static]
        if bad:
            raise packer.LeakError(f'{len(bad)} future message text(s) in native context')
        return msgs

    def predict_native(self, backend):
        from concurrent.futures import ThreadPoolExecutor
        msgs = self.native_messages()
        with ThreadPoolExecutor(self.native_samples) as ex:
            outs = list(ex.map(lambda _: backend.chat(msgs), range(self.native_samples)))
        exs, usage = [], outs[0][1] if outs else {}
        for i, (text, _) in enumerate(outs):
            act, body = native_mod.parse_action(text)
            lines = [x.strip() for x in body.splitlines() if x.strip()]
            label = {'none': '【不回】', 'later': '【先不回，晚点再说】', 'react': f'【只点了 {body}】'}.get(act)
            exs.append(dict(text=' / '.join(lines) if act == 'send' else label, p=round(1 / len(outs), 3),
                            why=f'第 {i + 1} 次抽样', action=act, react=body if act == 'react' else None))
        lat = self.latency()
        n = len(msgs)
        self.last_pred = dict(llm=dict(examples=exs, native=True), raw=None, usage=usage, at=self.now,
                              stat={k: v for k, v in lat.items() if k != 'dist'},
                              packet_chars=sum(len(m['content']) for m in msgs), native_turns=n)
        self._dist = lat['dist']
        return self.last_pred

    def advance(self, pick=None, force_no_reply=False):
        """按统计模型抽一个回复时间；回的话用大模型的示例（按 p 抽，或者你指定第几条）当她的回复。"""
        if not self.last_pred or self.last_pred['at'] != self.now:
            raise ValueError('先点“预测”')
        dist = self._dist
        tot = sum(m for _, m in dist)
        r, acc, lat = self.rng.random() * tot, 0.0, INF
        for t, m in sorted(dist):
            acc += m
            if acc >= r:
                lat = t
                break
        if force_no_reply or lat == INF or lat > NR_HORIZON:
            self.now += NR_HORIZON
            return dict(replied=False, waited_s=NR_HORIZON)
        exs = (self.last_pred.get('llm') or {}).get('examples') or []
        if not exs:
            raise ValueError('大模型没给示例回复，没法推进；可以手动输入她的回复')
        if pick is None:
            ws = [max(0.01, float(e.get('p', 0) or 0)) for e in exs]
            pick = self.rng.choices(range(len(exs)), weights=ws)[0]
        ex = exs[int(pick)]
        act = ex.get('action', 'send')
        if act == 'none':
            self.now += NR_HORIZON
            return dict(replied=False, waited_s=NR_HORIZON, used=int(pick))
        if act == 'later':
            lat = max(lat, self.rng.uniform(3600, 4 * 3600))
            self.now += lat
            return dict(replied=False, waited_s=lat, used=int(pick), later=True)
        self.now += lat
        if act == 'react':
            self.n += 1
            self.added.append(Msg(f's:{self.n}', self.now, 'H', 'reaction', f"[给对方上一条点了 {ex.get('react') or '❤'}]",
                                  'session', self.platform))
            return dict(replied=True, waited_s=lat, used=int(pick), text=[self.added[-1].text])
        parts = [p.strip() for p in re.split(r'\s*/\s*', ex['text']) if p.strip()]
        for i, p in enumerate(parts):
            if i:
                self.now += self.rng.uniform(3, 25)
            self.send(p, who='H')
        return dict(replied=True, waited_s=lat, used=int(pick), text=parts)

    def her_says(self, text, after_s=0):
        """手动指定她回了什么（比如你想试另一种走向）。"""
        self.now += max(0, float(after_s))
        for p in [x.strip() for x in text.split('/') if x.strip()]:
            self.send(p, who='H')

    def undo(self):
        if self.added:
            m = self.added.pop()
            self.now = self.added[-1].ts if self.added else self.cutoff
            return m.text

    def reality(self, n=15):
        """只给你看：截止时刻之后真实发生了什么。模型永远看不到。"""
        fut = [m for m in self.w.full.msgs if m.ts > self.cutoff and m.kind not in SKIP][:n]
        return [dict(who='她' if m.p == 'H' else '我', text=m.text or f'[{m.kind}]',
                     t_her=fmt_local(m.ts, self.w.tz_h), after=fmt_dur(m.ts - self.cutoff)) for m in fut]


class _ClampKB:
    """知识库永远按截止时刻查，不管会话时钟走到哪。"""
    def __init__(self, kb, cutoff):
        self.kb, self.cutoff = kb, cutoff

    def select(self, T, query, k=None):
        return self.kb.select(min(T, self.cutoff), query, k)

    def snapshot(self, T):
        return self.kb.snapshot(min(T, self.cutoff))

    def retrieve(self, T, query, k=6, exclude_after=None):
        lim = self.cutoff if exclude_after is None else min(exclude_after, self.cutoff)
        return self.kb.retrieve(min(T, self.cutoff), query, k, exclude_after=lim)


def parse_json(s):
    if not s:
        return None
    s = re.sub(r'^```(?:json)?|```$', '', s.strip(), flags=re.M)
    m = re.search(r'\{.*\}', s, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def fmt_dur(s):
    if s is None or s == INF:
        return '24小时内不回'
    s = float(s)
    if s < 120:
        return f'{s:.0f}秒'
    if s < 3600:
        return f'{s/60:.0f}分钟'
    if s < 86400:
        return f'{s/3600:.1f}小时'
    return f'{s/86400:.1f}天'
