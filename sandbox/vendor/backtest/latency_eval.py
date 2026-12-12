"""Rolling backtest of the latency models over every P message (script only, no LLM cost).

Score per anchor (censoring-aware log score, lower = better):
  event in bucket b            -> -log p_b
  censored at c (P spoke again) -> -log P(L > c)
Also: calibration at thresholds (anchors whose status at x is determined), 80% interval coverage,
per context class (hot / warm / cold) and per month. Warm-up: first WARMUP_DAYS of dyad data are not scored.
"""
import math, collections, json, datetime as dt
from .latency import (Anchors, SleepAt, StatModel, GenericModel, bucket_probs, surv, quantile_wall, INF, DAY)
from .items import NR_HORIZON, BUCKET_NAMES, bucket_of

WARMUP_DAYS = 14
EPS = 1e-3
THRESH = [('2分', 120), ('10分', 600), ('1时', 3600), ('4时', 4 * 3600)]


def outcome(r):
    """('event', wall_s) | ('nr', None) | ('cens', c) | None (unknowable)."""
    if r['excluded']:
        return None
    if r['event_ts'] is not None:
        L = r['event_ts'] - r['ts']
        return ('nr', None) if L > NR_HORIZON else ('event', L)
    if r['cens_ts'] is not None:
        c = r['cens_ts'] - r['ts']
        return ('nr', None) if c > NR_HORIZON else ('cens', c)
    return None


def run(dyad, models=None, max_anchors=None, max_share=0.03):
    sleep = SleepAt(dyad, max_share)
    A = Anchors(dyad, sleep)
    if models is None:
        models = [StatModel(A, sleep, name='完整统计模型'),
                  StatModel(A, sleep, use_sleep=False, name='去掉作息(按墙钟)'),
                  StatModel(A, sleep, use_class=False, name='去掉情境分层'),
                  StatModel(A, sleep, half_life_d=None, name='去掉近期加权'),
                  StatModel(A, SleepAt(dyad, 0.06), name='作息阈值放宽(6%)'),
                  GenericModel()]
        models[-1].name = '对照:普通人先验'
    t0 = A.rows[0]['ts'] + WARMUP_DAYS * DAY
    rows = [r for r in A.rows if r['ts'] >= t0 and outcome(r) is not None]
    if max_anchors:
        step = max(1, len(rows) // max_anchors)
        rows = rows[::step]
    per = []
    for r in rows:
        oc = outcome(r)
        rec = {'ts': r['ts'], 'cls': r['cls'], 'month': dt.datetime.fromtimestamp(r['ts'], dt.UTC).strftime('%Y-%m'),
               'oc': oc[0], 'val': oc[1], 'm': {}}
        for m in models:
            dist = m.predict(r['ts'], r['cls'], sleep) if isinstance(m, GenericModel) else m.predict(r['ts'], r['cls'], r['last_h'])
            bp = bucket_probs(dist, EPS)
            if oc[0] == 'event':
                ls = -math.log(bp[bucket_of(oc[1])])
            elif oc[0] == 'nr':
                ls = -math.log(bp[-1])
            else:
                ls = -math.log((surv(dist, oc[1]) + EPS) / (1 + EPS))
            cdf = {x: 1 - surv(dist, x) for _, x in THRESH}
            q10, q90 = quantile_wall(dist, .1), quantile_wall(dist, .9)
            rec['m'][m.name] = {'logscore': ls, 'cdf': cdf, 'q10': q10, 'q90': q90, 'bp': bp,
                                'p_nr': bp[-1], 'median': quantile_wall(dist, .5)}
        per.append(rec)
    return per, [m.name for m in models]


def summarize(per, names):
    out = {'n': len(per), 'by_outcome': dict(collections.Counter(p['oc'] for p in per)), 'models': {}}
    cut = sorted(p['ts'] for p in per)[int(len(per) * 0.6)]
    strata = {'全部': per, 'tune(前60%)': [p for p in per if p['ts'] < cut], 'holdout(后40%)': [p for p in per if p['ts'] >= cut]}
    for c in ('hot', 'warm', 'cold'):
        strata[{'hot': '热(她30分钟内说过话)', 'warm': '温(30分钟-6小时)', 'cold': '冷(她6小时以上没说话)'}[c]] = [p for p in per if p['cls'] == c]
    for name in names:
        S = {}
        for sname, rows in strata.items():
            if not rows:
                continue
            ls = sum(p['m'][name]['logscore'] for p in rows) / len(rows)
            ev = [p for p in rows if p['oc'] == 'event']
            cov = (sum(1 for p in ev if p['m'][name]['q10'] <= p['val'] <= p['m'][name]['q90']) / len(ev)) if ev else None
            S[sname] = {'n': len(rows), 'log_score': round(ls, 3), 'cov80': None if cov is None else round(cov, 3)}
        cal = {}
        for lab, x in THRESH:
            pts = []
            for p in per:
                if p['oc'] == 'event':
                    y = 1 if p['val'] <= x else 0
                elif p['oc'] == 'nr':
                    y = 0
                elif p['val'] >= x:
                    y = 0
                else:
                    continue
                pts.append((p['m'][name]['cdf'][x], y))
            bins = collections.defaultdict(list)
            for pr, y in pts:
                bins[min(9, int(pr * 10))].append((pr, y))
            cal[lab] = {'n': len(pts), 'mean_pred': round(sum(a for a, _ in pts) / len(pts), 3) if pts else None,
                        'observed': round(sum(b for _, b in pts) / len(pts), 3) if pts else None,
                        'ece': round(sum(abs(sum(a for a, _ in v) / len(v) - sum(b for _, b in v) / len(v)) * len(v) for v in bins.values()) / len(pts), 3) if pts else None,
                        'bins': {f'{k/10:.1f}': [len(v), round(sum(a for a, _ in v) / len(v), 2), round(sum(b for _, b in v) / len(v), 2)] for k, v in sorted(bins.items())}}
        months = collections.defaultdict(list)
        for p in per:
            months[p['month']].append(p['m'][name]['logscore'])
        out['models'][name] = {'strata': S, 'calibration': cal,
                               'by_month': {k: [len(v), round(sum(v) / len(v), 3)] for k, v in sorted(months.items())}}
    # model selection on tune only, reported on holdout
    best = min(names, key=lambda n: out['models'][n]['strata']['tune(前60%)']['log_score'])
    out['selected_on_tune'] = best
    out['selected_holdout'] = out['models'][best]['strata']['holdout(后40%)']
    return out
