"""Point-in-time latency model: "if P sends now, when does H answer?" (statistics, no LLM).

Anchors: every P message m. Event = H's next message (any dyad thread). Censored by P's next message
(P spoke again before H answered; P's own move is not H's behavior) or by the knowledge cutoff.

At forecast time T the model only sees:
  - anchors with ts < day_start(T), outcomes truncated at day_start(T)  (outcomes not yet known are censored)
  - H's sleep window fitted on H's own messages in the trailing SLEEP_DAYS before day_start(T)
Latency is learned in H-AWAKE seconds (weighted Kaplan-Meier, recency half-life), split by context class,
blended with the global curve when a class is thin, then mapped forward to wall-clock from T through
H's predicted sleep. Output = weighted atoms of wall-clock latency (inf = no answer); every model in this
file returns that same shape so they are scored identically.
"""
import bisect, math, datetime as dt
from .data import SKIP, T as M0
from .items import BUCKETS, NR_HORIZON

DAY = 86400
SLEEP_DAYS = 45
HALF_LIFE_D = 21
BLEND_K = 30.0            # pseudo-count for class->global shrinkage
DEFAULT_SLEEP = {'start_min': 60, 'length_min': 480}   # 01:00-09:00 local until enough data
MIN_SLEEP_N = 150
INF = float('inf')
GENERIC = dict(median_awake_s=900, sigma=2.0, p_never=0.08)   # generic-person prior (no H data)


def ctx_class(gap_since_h):
    """Context at the anchor: how long since H last said anything."""
    if gap_since_h is None or gap_since_h > 6 * 3600:
        return 'cold'
    return 'hot' if gap_since_h <= 1800 else 'warm'


def day_start(ts):
    return math.floor(ts / DAY) * DAY


class SleepAt:
    """H's sleep window as knowable at a given UTC day start (cached)."""
    def __init__(self, dyad, max_share=0.03):
        self.d = dyad
        self.max_share = max_share
        self.h_ts = [m.ts for m in dyad.msgs if m.p == 'H' and m.kind not in SKIP]
        self.cache = {}

    def profile(self, ts):
        ds = day_start(ts)
        if ds in self.cache:
            return self.cache[ds]
        prof = self.d.tz_profile('H')
        lo, hi = bisect.bisect_left(self.h_ts, ds - SLEEP_DAYS * DAY), bisect.bisect_left(self.h_ts, ds)
        window = self.h_ts[lo:hi]
        if len(window) >= MIN_SLEEP_N:
            prof.overall = M0.infer_sleep([prof.local(t) for t in window], max_share=self.max_share)
        else:
            prof.overall = dict(DEFAULT_SLEEP, n=len(window), default=True)
        prof.monthly = {}
        self.cache[ds] = prof
        return prof


INTERJECT_S = 45
ACTIVE_GRACE = 1800   # seen talking -> treated as awake for this long after her last message


def sleep_ctx(t0, t1, prof, last_h=None):
    """Scheduled sleep intervals, except that observed activity wins: a sleep block cannot start
    before last_h + ACTIVE_GRACE (she was evidently awake)."""
    out = []
    floor = (last_h + ACTIVE_GRACE) if last_h is not None else None
    for s, e in M0.sleep_intervals(t0, t1, prof):
        if floor is not None and s < floor:
            s = floor
        if e > s:
            out.append((s, e))
    return out


def awake_ctx(t0, t1, prof, last_h=None):
    if t1 <= t0:
        return 0.0
    return max(0.0, (t1 - t0) - sum(max(0.0, min(t1, e) - max(t0, s)) for s, e in sleep_ctx(t0, t1, prof, last_h)))


def wall_from_awake(t0, a, prof, horizon=NR_HORIZON, last_h=None):
    """Wall seconds after t0 until `a` awake seconds have accumulated (inf if beyond horizon)."""
    if a == INF:
        return INF
    if a <= 0:
        return 0.0
    sl = sleep_ctx(t0, t0 + horizon + DAY, prof, last_h)
    t, need = t0, a
    for s, e in sorted(sl):
        if e <= t:
            continue
        if s > t:
            if t + need <= s:
                return t + need - t0
            need -= s - t
        t = max(t, e)
    w = t + need - t0
    return w if w <= horizon else INF


class Anchors:
    def __init__(self, dyad, sleep):
        ms = [m for m in dyad.msgs if m.kind not in SKIP]
        self.rows = []      # dicts: ts, cls, h_ts (next H), p_ts (next P), awake_full
        nextH = nextP = None
        tmp = []
        for m in reversed(ms):
            if m.p == 'P':
                tmp.append((m.ts, nextH, nextP))
                nextP = m.ts
            else:
                nextH = m.ts
        tmp.reverse()
        last_h = None
        hi = 0
        h_list = [m.ts for m in ms if m.p == 'H']
        for ts, nh, np_ in tmp:
            k = bisect.bisect_left(h_list, ts)
            gap = ts - h_list[k - 1] if k > 0 else None
            prof = sleep.profile(ts)           # profile knowable on the anchor's own day
            end = nh if (nh is not None and (np_ is None or nh <= np_)) else None
            cens = np_ if end is None else None
            excl = dyad.in_gap(ts, (end or cens or ts + NR_HORIZON))
            # overlap (same definition as M0 trunk, interject_sec=45): P cut in <=45s after H spoke and H kept
            # going <=45s later -> H was mid-thought, not replying. Not a latency observation.
            overlap = (gap is not None and gap <= INTERJECT_S and end is not None and end - ts <= INTERJECT_S)
            excl = excl or overlap
            last_h = h_list[k - 1] if k > 0 else None
            row = dict(ts=ts, cls=ctx_class(gap), next_h=nh, next_p=np_, event_ts=end, cens_ts=cens,
                       excluded=excl, prof=prof, last_h=last_h)
            stop = end if end is not None else (cens if cens is not None else ts + 3 * DAY)
            row['stop_full'] = stop
            row['dur_full'] = self._awake(ts, stop, prof, last_h)
            self.rows.append(row)
        self.ts = [r['ts'] for r in self.rows]

    @staticmethod
    def _awake(t0, t1, prof, last_h=None):
        if t1 - t0 <= 0:
            return 0.0
        if t1 - t0 < 3 * DAY:
            return awake_ctx(t0, t1, prof, last_h)
        return awake_ctx(t0, t0 + 3 * DAY, prof, last_h) + (t1 - t0 - 3 * DAY) * 0.7

    def observed_at(self, r, cutoff):
        """(duration_awake, event_flag) as knowable at cutoff (outcomes after cutoff are censored)."""
        if r['stop_full'] <= cutoff:
            return r['dur_full'], r['event_ts'] is not None
        return self._awake(r['ts'], cutoff, r['prof'], r['last_h']), False


def weighted_km(obs):
    """obs: (dur, event, weight). Returns atoms [(t, mass)] + tail mass at INF."""
    obs = sorted(obs)
    total = sum(w for _, _, w in obs)
    if total <= 0:
        return [], 1.0
    at_risk, S, atoms = total, 1.0, []
    i = 0
    while i < len(obs):
        t = obs[i][0]; d = c = 0.0
        while i < len(obs) and obs[i][0] == t:
            if obs[i][1]: d += obs[i][2]
            else: c += obs[i][2]
            i += 1
        if d > 0 and at_risk > 0:
            h = d / at_risk
            atoms.append((t, S * h)); S *= (1 - h)
        at_risk -= d + c
    return atoms, S


def compress(atoms, per_decade=12):
    """Merge atoms on a log grid (keeps the shape, makes the wall-clock transform cheap)."""
    g = {}
    for t, m in atoms:
        k = -1 if t < 1 else int(math.log10(t) * per_decade)
        a = g.setdefault(k, [0.0, 0.0]); a[0] += t * m; a[1] += m
    return [(tm / m if m else 0.0, m) for tm, m in g.values()]


def mix(a, b, wa):
    (aa, ta), (bb, tb) = a, b
    return [(t, m * wa) for t, m in aa] + [(t, m * (1 - wa)) for t, m in bb], ta * wa + tb * (1 - wa)


class StatModel:
    def __init__(self, anchors, sleep, use_sleep=True, use_class=True, half_life_d=HALF_LIFE_D, name='stat'):
        self.A, self.sleep = anchors, sleep
        self.use_sleep, self.use_class, self.hl = use_sleep, use_class, half_life_d
        self.name = name
        self.cache = {}

    def _curves(self, T):
        ds = day_start(T)
        if ds in self.cache:
            return self.cache[ds]
        k = bisect.bisect_left(self.A.ts, ds)
        by = {'all': []}
        for r in self.A.rows[:k]:
            if r['excluded']:
                continue
            dur, ev = self.A.observed_at(r, ds)
            if not self.use_sleep:
                stop = (r['event_ts'] if ev else min(r['cens_ts'] or INF, ds))
                dur = stop - r['ts']
            w = 0.5 ** ((ds - r['ts']) / (self.hl * DAY)) if self.hl else 1.0
            by['all'].append((dur, ev, w))
            by.setdefault(r['cls'], []).append((dur, ev, w))
            if r['cls'] != 'hot':
                by.setdefault('not_hot', []).append((dur, ev, w))
        curves = {c: (weighted_km(o), sum(x[2] for x in o)) for c, o in by.items()}
        self.cache[ds] = curves
        return curves

    def predict(self, T, cls, last_h=None):
        cv = self._curves(T)
        g, ng = cv['all']
        if ng < 5:
            return GenericModel().predict(T, cls, self.sleep)
        if self.use_class and cls in cv:
            # hierarchical shrinkage: class -> (warm+cold pool for non-hot) -> all
            parent, npar = g, ng
            if cls != 'hot' and 'not_hot' in cv:
                nh_, nnh = cv['not_hot']
                parent, npar = mix(nh_, g, nnh / (nnh + BLEND_K)), nnh
            c, nc = cv[cls]
            dist = mix(c, parent, nc / (nc + BLEND_K))
        else:
            dist = g
        atoms, tail = compress(dist[0]), dist[1]
        if self.use_sleep:
            prof = self.sleep.profile(T)
            out = [(wall_from_awake(T, a, prof, last_h=last_h), m) for a, m in atoms]
        else:
            out = [(a if a <= NR_HORIZON else INF, m) for a, m in atoms]
        out.append((INF, tail))
        return out


class GenericModel:
    """Control: a generic texter. Log-normal awake latency, generic 01-09 sleep, fixed no-reply share."""
    name = 'generic'

    def predict(self, T, cls, sleep=None, n=40):
        from statistics import NormalDist
        nd = NormalDist(math.log(GENERIC['median_awake_s']), GENERIC['sigma'])
        prof = None
        if sleep is not None:
            prof = sleep.d.tz_profile('H'); prof.overall = dict(DEFAULT_SLEEP); prof.monthly = {}
        w = (1 - GENERIC['p_never']) / n
        out = []
        for i in range(n):
            a = math.exp(nd.inv_cdf((i + 0.5) / n))
            out.append((wall_from_awake(T, a, prof) if prof else (a if a <= NR_HORIZON else INF), w))
        out.append((INF, GENERIC['p_never']))
        return out


def surv(dist, c):
    """P(latency > c) under a predicted distribution."""
    tot = sum(m for _, m in dist) or 1.0
    return sum(m for t, m in dist if t > c) / tot


def bucket_probs(dist, eps=1e-3):
    tot = sum(m for _, m in dist) or 1.0
    edges = [0] + [ub for _, ub in BUCKETS]
    ps = []
    for lo, hi in zip(edges, edges[1:]):
        ps.append(sum(m for t, m in dist if (t > lo or (lo == 0 and t >= 0)) and t <= hi) / tot)
    ps.append(sum(m for t, m in dist if t > NR_HORIZON) / tot)
    ps = [p + eps for p in ps]
    s = sum(ps)
    return [p / s for p in ps]


def quantile_wall(dist, q):
    tot = sum(m for _, m in dist) or 1.0
    acc = 0.0
    for t, m in sorted(dist):
        acc += m / tot
        if acc >= q:
            return t
    return INF
