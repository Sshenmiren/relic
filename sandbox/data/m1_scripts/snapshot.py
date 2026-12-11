"""Snapshot-at-T over the exported claims.jsonl (no DB needed).

    from snapshot import load, as_of
    claims = load('/mnt/project-files/relic/m1/claims.jsonl')
    visible = as_of(claims, '2026-09-01T00:00:00Z')            # backtest default
    live    = as_of(claims, T, include_narratives=True, statuses=('verified', 'pending'))

Isolation rule: a claim is visible at T only if known_at <= T. Defaults follow PLAN.md:
verified only, chat provenance only (user narratives without chat source are not used in backtests),
confidence >= 0.5.
"""
import json, datetime as dt

def _t(x):
    if isinstance(x, (int, float)): return float(x)
    return dt.datetime.fromisoformat(x.replace('Z', '+00:00')).timestamp()

def load(path):
    return [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]

def as_of(claims, T, min_conf=0.5, statuses=('verified',), include_narratives=False, subjects=None):
    t = _t(T)
    out = []
    for c in claims:
        if c.get('known_at') is None or _t(c['known_at']) > t: continue
        if c['status'] not in statuses or c['confidence'] < min_conf: continue
        if c['provenance'] != 'chat' and not include_narratives: continue
        if subjects and c['subject'] not in subjects: continue
        out.append(c)
    return out
