"""Prediction items.

An item is a cutoff T = the moment P sent the LAST message of a P turn (P then stayed quiet
until H answered). Question asked at T: "if P sends nothing more, does H reply, when, and with what?"
Conditioning on "P stays quiet" is deliberate: P's next move is the user's own decision, not H's behavior.

Outcome (scored, never shown to the predictor):
  reply_ts      first non-system H message after T in ANY dyad thread (cross-platform replies count)
  wall_s        reply_ts - T
  bucket        ordinal latency bucket on wall-clock (see BUCKETS); 'NR' = no reply within NR_HORIZON
  reply_msgs    H's whole reply turn (until P speaks again), capped
Items whose window [T, T+horizon] touches a coverage gap or the end of data are dropped (unknowable).
"""
from dataclasses import dataclass, field
from .data import SKIP

NR_HORIZON = 24 * 3600
INTERRUPT_S = 45
# (name, upper bound in wall seconds)
BUCKETS = [('≤2分', 120), ('2-10分', 600), ('10-60分', 3600), ('1-4时', 4 * 3600), ('4-24时', NR_HORIZON)]
BUCKET_NAMES = [b[0] for b in BUCKETS] + ['不回(24h)']


def bucket_of(wall_s):
    if wall_s is None or wall_s > NR_HORIZON:
        return len(BUCKETS)
    for i, (_, ub) in enumerate(BUCKETS):
        if wall_s <= ub:
            return i
    return len(BUCKETS)


@dataclass
class Item:
    idx: int                 # index of P's last message in dyad.msgs
    T: float
    p_turn: list             # P's messages in this turn (all <= T)
    reply_ts: float = None
    wall_s: float = None
    bucket: int = None
    reply_msgs: list = field(default_factory=list)
    hot: bool = False        # H sent something within 30 min before P's turn started
    platform: str = ''
    interrupted: bool = False  # P cut in within INTERRUPT_S of her last reply msg and she went on within INTERRUPT_S


def build_items(d, hot_window=1800, max_reply_msgs=8):
    ms = d.msgs
    real = [i for i, m in enumerate(ms) if m.kind not in SKIP]
    end_ts = ms[-1].ts
    items = []
    k = 0
    while k < len(real):
        i = real[k]
        if ms[i].p != 'P':
            k += 1; continue
        # extend P turn
        j = k
        while j + 1 < len(real) and ms[real[j + 1]].p == 'P':
            j += 1
        last = real[j]
        T = ms[last].ts
        p_turn = [ms[x] for x in real[k:j + 1]]
        nxt = real[j + 1] if j + 1 < len(real) else None
        it = Item(idx=last, T=T, p_turn=p_turn, platform=ms[last].platform)
        prev_h = [ms[x].ts for x in real[max(0, k - 50):k] if ms[x].p == 'H']
        it.hot = bool(prev_h) and (p_turn[0].ts - prev_h[-1]) <= hot_window
        if nxt is not None:
            it.reply_ts = ms[nxt].ts
            it.wall_s = it.reply_ts - T
            r = j + 1
            while r < len(real) and ms[real[r]].p == 'H' and len(it.reply_msgs) < max_reply_msgs:
                it.reply_msgs.append(ms[real[r]]); r += 1
            if it.reply_msgs and r < len(real) and ms[real[r]].p == 'P' and ms[real[r]].ts - it.reply_msgs[-1].ts <= INTERRUPT_S:
                q = r
                while q < len(real) and ms[real[q]].p == 'P':
                    q += 1
                it.interrupted = q < len(real) and ms[real[q]].ts - ms[real[r]].ts <= INTERRUPT_S
        it.bucket = bucket_of(it.wall_s)
        horizon_end = T + NR_HORIZON if it.bucket == len(BUCKETS) else it.reply_ts
        overlap = bool(prev_h) and (p_turn[0].ts - prev_h[-1]) <= 45 and it.wall_s is not None and it.wall_s <= 45
        ok = not overlap and not d.in_gap(T, horizon_end) and (it.reply_ts is not None or end_ts - T > NR_HORIZON)
        if ok:
            items.append(it)
        k = j + 1
    return items
