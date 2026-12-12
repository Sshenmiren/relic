"""RELIC M0 time engine: sleep inference, awake-time latency, silence events.

All math is per person in that person's IANA zone (DST-aware via zoneinfo),
so a timezone offset is never mistaken for silence: latency only counts the
replier's own awake hours. A person may have tz_periods (travel / relocation);
sleep windows are inferred per calendar month so schedule drift is tracked.
"""
import datetime as dt, math, collections
from zoneinfo import ZoneInfo

BIN_MIN = 15
NBINS = 24 * 60 // BIN_MIN
SKIP_KINDS = {'system', 'unsent_or_empty', 'call'}
MIN_MONTH_N = 80

def _d(s):
    return dt.datetime.fromisoformat(s).replace(tzinfo=dt.UTC).timestamp()

class Profile:
    def __init__(self, pid, tz, tz_periods=()):
        self.pid, self.tz = pid, tz
        self.periods = sorted((_d(p['from']), _d(p['to']) + 86400, p['tz']) for p in tz_periods)
        self.overall = None
        self.monthly = {}

    def tz_at(self, ts):
        for a, b, tz in self.periods:
            if a <= ts < b: return tz
        return self.tz

    def local(self, ts):
        return dt.datetime.fromtimestamp(ts, dt.UTC).astimezone(ZoneInfo(self.tz_at(ts)))

    def fit(self, ts_list):
        self.overall = infer_sleep([self.local(t) for t in ts_list])
        by = collections.defaultdict(list)
        for t in ts_list:
            lt = self.local(t); by[lt.strftime('%Y-%m')].append(lt)
        self.monthly = {m: infer_sleep(v) for m, v in by.items() if len(v) >= MIN_MONTH_N}
        return self

    def window(self, local_date):
        return self.monthly.get(local_date.strftime('%Y-%m'), self.overall)

def bins(local_times):
    h = [0] * NBINS
    for t in local_times: h[(t.hour * 60 + t.minute) // BIN_MIN] += 1
    return h

def _night(s, L):
    mid = (s * BIN_MIN + L * BIN_MIN / 2) % 1440
    return mid >= 23 * 60 or mid <= 9 * 60   # sleep midpoint between 23:00 and 09:00 local

def infer_sleep(local_times, max_share=0.03, min_h=5.0, max_h=10.0, min_night_h=2.5):
    """Longest circular window (min_h..max_h hours) holding <= max_share of messages.
    If that window is not nocturnal, retry restricted to nocturnal windows down to
    min_night_h hours (flag 'short_night'), since a daytime gap is more likely class/work."""
    h = bins(local_times); n = sum(h) or 1
    def best_for(L, night_only=False):
        c = [(sum(h[(s + k) % NBINS] for k in range(L)), s) for s in range(NBINS) if not night_only or _night(s, L)]
        return min(c) if c else (n, 0)
    def search(lo_h, night_only):
        L = int(max_h * 60 // BIN_MIN)
        while L >= int(lo_h * 60 // BIN_MIN):
            cnt, s = best_for(L, night_only)
            if cnt / n <= max_share: return (s, L, cnt / n)
            L -= 1
        return None
    flag = None
    pick = search(min_h, False)
    if pick is None or not _night(pick[0], pick[1]):
        alt = search(min_night_h, True)
        if alt: pick, flag = alt, ('short_night' if alt[1] * BIN_MIN < min_h * 60 else 'night_preferred')
    if pick is None:
        L = 6 * 60 // BIN_MIN; cnt, s = best_for(L); pick = (s, L, cnt / n)
    s, L, share = pick
    conf = round(min(1.0, math.log10(max(n, 1)) / 3) * (1 - min(share / max_share, 1) * 0.5), 2)
    return {'start_min': s * BIN_MIN, 'length_min': L * BIN_MIN, 'share': round(share, 4), 'n': n,
            'confidence': conf, 'night_plausible': _night(s, L), 'flag': flag}

def fmt_window(w):
    s = w['start_min']; e = (s + w['length_min']) % 1440
    return f"{s//60:02d}:{s%60:02d}-{e//60:02d}:{e%60:02d}"

def sleep_intervals(t0, t1, prof):
    out = []
    d = prof.local(t0).date() - dt.timedelta(days=1)
    d1 = prof.local(t1).date() + dt.timedelta(days=1)
    while d <= d1:
        noon = dt.datetime.combine(d, dt.time(12)).replace(tzinfo=dt.UTC).timestamp()
        z = ZoneInfo(prof.tz_at(noon))
        w = prof.window(d)
        start = dt.datetime.combine(d, dt.time()) + dt.timedelta(minutes=w['start_min'])
        out.append((start.replace(tzinfo=z).timestamp(),
                    (start + dt.timedelta(minutes=w['length_min'])).replace(tzinfo=z).timestamp()))
        d += dt.timedelta(days=1)
    return out

def awake_seconds(t0, t1, prof):
    if t1 <= t0: return 0.0
    asleep = sum(max(0.0, min(t1, e) - max(t0, s)) for s, e in sleep_intervals(t0, t1, prof))
    return max(0.0, (t1 - t0) - asleep)

def turns(rows):
    """rows: (ts, person, kind, thread) sorted. Collapse consecutive same-person messages."""
    out = []
    for ts, p, k, th in rows:
        if k in SKIP_KINDS or p is None: continue
        if out and out[-1]['p'] == p:
            out[-1]['last'] = ts; out[-1]['n'] += 1; out[-1]['threads'].add(th)
        else:
            out.append({'p': p, 'first': ts, 'last': ts, 'n': 1, 'threads': {th}})
    return out

def latencies(tl, profs, gaps=()):
    """Per turn change: replier, raw secs, awake secs (replier's own zone and sleep).
    gaps: (start_ts, end_ts) coverage holes; a latency spanning one is flagged, not trusted."""
    res = []
    for a, b in zip(tl, tl[1:]):
        r = b['p']
        span_gap = any(a['last'] < ge and gs < b['first'] for gs, ge in gaps)  # overlaps a coverage hole
        res.append({'replier': r, 'from': a['last'], 'to': b['first'], 'raw': b['first'] - a['last'],
                    'awake': awake_seconds(a['last'], b['first'], profs[r]),
                    'cross_platform': not (a['threads'] & b['threads']), 'coverage_gap': span_gap})
    return res

def pct(xs, q):
    xs = sorted(xs)
    if not xs: return None
    i = (len(xs) - 1) * q
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)

def silence_events(lats, q=0.9):
    """Silence = reply whose awake latency exceeds the replier's personal q-percentile.
    Latencies spanning a coverage gap are excluded from both threshold and events."""
    ok = [l for l in lats if not l['coverage_gap']]
    thr = {r: pct([l['awake'] for l in ok if l['replier'] == r], q) for r in {l['replier'] for l in ok}}
    ev = [dict(l, threshold=thr[l['replier']]) for l in ok if l['awake'] > thr[l['replier']]]
    return ev, thr
