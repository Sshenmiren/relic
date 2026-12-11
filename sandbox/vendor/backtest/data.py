"""Load the M0 SQLite into an in-memory dyad timeline the backtest can slice by time.

Everything downstream asks "what was knowable at T"; this module only provides raw rows,
it never pre-computes anything over the full timeline (that would leak the future).
"""
import json, os, sqlite3, sys, datetime as dt
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'm0scripts'))
import timeline as T  # noqa: E402  (M0 time engine: Profile, awake_seconds, SKIP_KINDS)

import re
SKIP = T.SKIP_KINDS
REACT = re.compile(r'^(?:Reacted (.+?) to your message|Liked a message|对.*消息.*回应|赞了一条消息)\s*$')
ATTACH = {'你发送了附件。', 'You sent an attachment.', '对方发送了附件。'}


@dataclass
class Msg:
    id: str
    ts: float
    p: str            # 'P' or 'H'
    kind: str
    text: str
    thread: str
    platform: str


@dataclass
class Dyad:
    msgs: list                      # sorted by ts, only P/H in dyad threads
    people: dict                    # people.json
    gaps: list                      # (start_ts, end_ts) coverage holes (not silence)
    hidden_thread_notes: set = field(default_factory=set)

    def tz_profile(self, pid):
        p = self.people['persons'][pid]
        return T.Profile(pid, p['tz'], p.get('tz_periods', []))

    def in_gap(self, a, b):
        return any(a < ge and gs < b for gs, ge in self.gaps)


def load(db, cfg_dir):
    c = sqlite3.connect(db)
    ppl = json.load(open(os.path.join(cfg_dir, 'people.json'), encoding='utf-8'))
    amap = {(raw, tid): pid for raw, tid, pid in c.execute("SELECT raw,thread_id,person_id FROM alias")}
    rows = c.execute("""SELECT m.id,m.ts,m.sender_raw,m.kind,m.text,m.thread_id,t.kind
                        FROM message m JOIN thread t ON t.id=m.thread_id
                        WHERE t.status='dyad' ORDER BY m.ts""").fetchall()
    msgs = []
    for mid, ts, raw, kind, text, tid, plat in rows:
        pid = amap.get((raw, tid))
        if pid not in ('P', 'H'):
            continue
        kind, text = kind or 'text', (text or '').strip()
        r = REACT.match(text)
        if r:
            kind, text = 'reaction', f"[给对方上一条点了 {r.group(1) or '❤'}]"
        elif text in ATTACH:
            kind, text = 'media', '[附件]'
        elif text.endswith('(edited)'):
            text = text[:-len('(edited)')].strip()
            # IG keeps both the original and the edited copy; drop the original
            for j in range(len(msgs) - 1, max(-1, len(msgs) - 4), -1):
                o = msgs[j]
                if o.p == pid and ts - o.ts < 600 and o.text and text.startswith(o.text[:4]):
                    del msgs[j]
                    break
        msgs.append(Msg(mid, ts, pid, kind, text, tid, plat))
    # coverage gaps: same rule as M0 (>= suspect_gap_days with no dyad message, minus confirmed real silence) + configured
    gap_days = ppl.get('suspect_gap_days', 7)
    real = [(T._d(g['from']), T._d(g['to'])) for g in ppl.get('confirmed_real_silence', [])]
    dts = [m.ts for m in msgs if m.kind not in SKIP]
    gaps = [(a, b) for a, b in zip(dts, dts[1:]) if b - a >= gap_days * 86400
            and not any(rs <= a and b <= re_ for rs, re_ in real)]
    gaps += [(T._d(g['from']), T._d(g['to'])) for g in ppl.get('coverage_gaps', [])]
    return Dyad(msgs, ppl, gaps)


def fmt_local(ts, tz):
    return dt.datetime.fromtimestamp(ts, dt.UTC).astimezone(T.ZoneInfo(tz)).strftime('%Y-%m-%d %H:%M')
