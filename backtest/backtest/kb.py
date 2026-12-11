"""Knowledge-base interface the backtest consumes, plus a stub built straight from M0 data.

The real M1/M2 KB (other thread) must implement the same two calls:

  snapshot(T) -> list[Claim]          claims with known_at <= T (valid_to may be < T: then it's history)
  retrieve(T, query, k) -> list[Mem]  past evidence with ts <= T relevant to `query`

Hard rules enforced here AND re-checked by packer.assert_point_in_time():
  - nothing with known_at > T / ts > T
  - claims whose source is the user's own recollection with no chat provenance are dropped
  - claims with status 'pending' (待确认) on relationship/identity of people are dropped
  - user interpretations (source 'user_interpretation') never enter
"""
import json, math, os, re, collections, bisect
from dataclasses import dataclass, field, asdict
from .data import SKIP

EXCLUDED_SOURCES = {'user_recollection', 'user_interpretation', 'user_hope'}


@dataclass
class Claim:
    id: str
    subject: str            # 'H', 'P', 'dyad', third-party id
    kind: str               # identity | style | relationship | event | trait | state
    text: str
    valid_from: float
    valid_to: float = None  # None = still valid as far as known at T
    known_at: float = 0.0
    confidence: float = 0.5
    source: str = 'chat'
    provenance: list = field(default_factory=list)   # message ids
    status: str = 'confirmed'                          # confirmed/verified | pending | retracted
    sarcasm_risk: object = None                        # high/medium or >=0.5 -> not packed (literal reading misleads)


@dataclass
class Mem:
    ts: float
    text: str               # a short excerpt (few lines) around an old message
    ids: list
    score: float


def admissible(c, T):
    if c.known_at > T or c.valid_from > T:
        return False
    if c.source in EXCLUDED_SOURCES and not c.provenance:
        return False
    if c.status in ('pending', 'retracted', 'pending_user', 'rejected'):
        return False
    risk = getattr(c, 'sarcasm_risk', None)
    if risk in ('high', 'medium') or (isinstance(risk, (int, float)) and risk >= 0.5):
        return False
    return True


def grams(s):
    s = re.sub(r'\s+', '', s.lower())
    return {s[i:i + 2] for i in range(len(s) - 1)}


class StubKB:
    """Until M1 lands: identity claims from config, nothing narrated, retrieval = char-bigram TF-IDF
    over old dyad lines (both speakers, so H's lines come with what prompted them)."""

    def __init__(self, dyad, cfg_dir):
        self.d = dyad
        self.claims = []
        ppl = dyad.people
        t0 = dyad.msgs[0].ts
        self.claims.append(Claim('id:H:tz', 'H', 'identity', f"她所在时区 {ppl['persons']['H']['tz']}", t0, None, t0, 0.9, 'config'))
        for p in ppl['persons']['P'].get('tz_periods', []):
            from .data import T as M0
            a, b = M0._d(p['from']), M0._d(p['to']) + 86400
            # P's location is knowable from chat as it happens -> known_at = valid_from
            self.claims.append(Claim('id:P:tz:' + p['from'], 'P', 'identity', f"P 当时在 {p['tz']}", a, b, a, 0.8, 'config'))
        self.claims.append(Claim('id:P:tz:base', 'P', 'identity', f"P 常驻时区 {ppl['persons']['P']['tz']}",
                                 t0, None, t0, 0.8, 'config'))
        nar = os.path.join(cfg_dir, 'narratives.json')
        if os.path.exists(nar):
            for n in json.load(open(nar, encoding='utf-8')):
                from .data import T as M0
                self.claims.append(Claim('nar:' + n['id'], 'dyad', 'event', n['event'], M0._d(n['window_from'][:10]),
                                         M0._d(n['window_to'][:10]), M0._d(n['known_at'][:10]) if n.get('known_at') else 0,
                                         n.get('confidence', .5), n.get('source', 'user_recollection'), n.get('provenance', [])))
        # retrieval index: windows of 4 messages ending at an H message
        ms = [m for m in dyad.msgs if m.kind not in SKIP and m.text]
        self.docs = []
        for i, m in enumerate(ms):
            if m.p != 'H':
                continue
            win = ms[max(0, i - 3):i + 1]
            self.docs.append((m.ts, win))
        self.doc_ts = [t for t, _ in self.docs]
        df = collections.Counter()
        self.doc_g = []
        for _, win in self.docs:
            g = grams(' '.join(x.text for x in win))
            self.doc_g.append(g)
            df.update(g)
        self.df, self.N = df, len(self.docs)

    def snapshot(self, T):
        return [c for c in self.claims if admissible(c, T)]

    def retrieve(self, T, query, k=6, exclude_after=None):
        """exclude_after: ignore docs newer than this (the recent-chat window already shows them)."""
        lim = bisect.bisect_right(self.doc_ts, exclude_after if exclude_after is not None else T)
        q = grams(query)
        if not q:
            return []
        scored = []
        for i in range(lim):
            g = self.doc_g[i]
            inter = q & g
            if not inter:
                continue
            s = sum(math.log(self.N / (1 + self.df[x])) for x in inter) / math.sqrt(len(g) + 5)
            scored.append((s, i))
        scored.sort(reverse=True)
        out, used = [], []
        for s, i in scored:
            ts, win = self.docs[i]
            if any(abs(ts - u) < 1800 for u in used):
                continue
            used.append(ts)
            out.append(Mem(ts, '\n'.join(f"{'她' if x.p == 'H' else 'P'}: {x.text[:120]}" for x in win), [x.id for x in win], round(s, 2)))
            if len(out) >= k:
                break
        return out


class M1KB(StubKB):
    """Adapter for the M1 export (/mnt/project-files/relic/m1/claims.jsonl).
    Uses M1's own as_of() (verified, chat provenance, conf>=0.5, known_at<=T), then additionally drops
    sarcasm_risk med/high. Retrieval over old chat lines is inherited from StubKB."""
    MAX_CLAIMS = 25

    def __init__(self, dyad, cfg_dir, claims_path, m1_scripts):
        super().__init__(dyad, cfg_dir)
        import sys
        sys.path.insert(0, m1_scripts)
        from snapshot import load as m1_load, as_of as m1_as_of
        self._as_of = m1_as_of
        self.raw = m1_load(claims_path)
        from .data import T as M0
        import datetime as _dt
        def ts(s):
            if s is None: return None
            s = s.replace('Z', '+00:00')
            d = _dt.datetime.fromisoformat(s if 'T' in s else s + 'T00:00:00+00:00')
            if d.tzinfo is None: d = d.replace(tzinfo=_dt.UTC)
            return d.timestamp()
        self._ts = ts

    def _conv(self, c):
        return Claim(c['id'], c.get('subject', ''), c.get('kind', 'fact'), c['text'], self._ts(c.get('valid_from')) or self._ts(c['known_at']),
                     self._ts(c.get('valid_to')), self._ts(c['known_at']), c['confidence'], c.get('provenance', 'chat'),
                     c.get('source_msg_ids') or [], 'confirmed' if c['status'] == 'verified' else c['status'],
                     {'med': 'medium'}.get(c.get('sarcasm_risk'), c.get('sarcasm_risk')))

    def snapshot(self, T):
        iso = __import__('datetime').datetime.fromtimestamp(T, __import__('datetime').UTC).strftime('%Y-%m-%dT%H:%M:%SZ')
        cl = [self._conv(c) for c in self._as_of(self.raw, iso)]
        # identity/config claims from the stub (tz etc.) + M1 claims, all re-checked
        return [c for c in super().snapshot(T) + cl if admissible(c, T)]

    def self_reports(self, T):
        """Her questionnaire answers known by T (pending by nature: self-description, not observed behavior)."""
        return [c for c in self.raw if c.get('provenance') == 'self_report' and c.get('known_at')
                and c.get('status') != 'retracted' and self._ts(c['known_at']) <= T]

    def select(self, T, query, k=None):
        """Packet-sized subset: half most relevant to the current talk, half most recently learned."""
        k = k or self.MAX_CLAIMS
        cl = self.snapshot(T)
        cfg = [c for c in cl if c.source == 'config']
        rest = [c for c in cl if c.source != 'config']
        if len(rest) <= k:
            return cfg + rest
        q = grams(query)
        rel = sorted(rest, key=lambda c: -len(q & grams(c.text)) / math.sqrt(len(grams(c.text)) + 3))[:k // 2]
        ids = {c.id for c in rel}
        rec = [c for c in sorted(rest, key=lambda c: -c.known_at) if c.id not in ids][:k - len(rel)]
        return cfg + sorted(rel + rec, key=lambda c: c.known_at)
