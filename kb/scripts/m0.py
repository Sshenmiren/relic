"""RELIC M0 one-command runner.
Usage: m0.py --db DB --config CONFIG_DIR --out REPORT_DIR SRC [SRC...]
"""
import argparse, os, sys, json, sqlite3, datetime as dt, collections
sys.path.insert(0, os.path.dirname(__file__))
from ingest import connect, ingest_path
from m0_load import apply_config
import timeline as T

def person_of(c):
    m = {}
    for plat, raw, tid, pid in c.execute("SELECT platform,raw,thread_id,person_id FROM alias"):
        m[(raw, tid)] = pid
    return m

def run(db, cfg, out, srcs):
    if os.path.exists(db): os.remove(db)
    c = connect(db)
    for s in srcs: ingest_path(c, s)
    apply_config(c, cfg)
    os.makedirs(out, exist_ok=True)
    ppl = json.load(open(os.path.join(cfg, 'people.json'), encoding='utf-8'))
    people = {pid: p['tz'] for pid, p in ppl['persons'].items()}
    pmap = person_of(c)
    rows = c.execute("SELECT m.ts,m.sender_raw,m.kind,m.thread_id,t.status FROM message m JOIN thread t ON t.id=m.thread_id ORDER BY m.ts").fetchall()
    tag = lambda raw, tid: pmap.get((raw, tid))
    dyad = [(ts, tag(r, th), k, th) for ts, r, k, th, st in rows if st == 'dyad']
    # sleep: P from all his sent messages anywhere; H from dyad only
    sent = collections.defaultdict(list)
    for ts, r, k, th, st in rows:
        p = tag(r, th)
        if p and k not in T.SKIP_KINDS and (p == 'P' or st == 'dyad'): sent[p].append(ts)
    profs = {pid: T.Profile(pid, p['tz'], p.get('tz_periods', [])).fit(sent[pid]) for pid, p in ppl['persons'].items()}
    # coverage gaps: dyad holes >= GAP_DAYS are treated as suspected export gaps (not silence)
    gap_days = ppl.get('suspect_gap_days', 7)
    dts = sorted(ts for ts, p, k, th in dyad if k not in T.SKIP_KINDS)
    real = [(T._d(g['from']), T._d(g['to'])) for g in ppl.get('confirmed_real_silence', [])]
    holes = [(a, b) for a, b in zip(dts, dts[1:]) if b - a >= gap_days * 86400
             and not any(rs <= a and b <= re_ for rs, re_ in real)]
    holes += [(T._d(g['from']), T._d(g['to'])) for g in ppl.get('coverage_gaps', [])]
    tl = T.turns(dyad)
    lats = T.latencies(tl, profs, holes)
    ev, thr = T.silence_events(lats)
    la = T.ZoneInfo(people['P'])
    days = sorted({dt.datetime.fromtimestamp(ts, dt.UTC).astimezone(la).date() for ts in dts})
    gaps = [(a, b, (b - a).days - 1) for a, b in zip(days, days[1:]) if (b - a).days > 3]
    W = lambda w: dict(w, window=T.fmt_window(w))
    res = {'sleep': {p: dict(W(profs[p].overall), tz=people[p]) for p in profs},
           'sleep_monthly': {p: {m: W(w) for m, w in sorted(profs[p].monthly.items())} for p in profs},
           'latency': {p: {'n': sum(1 for l in lats if l['replier'] == p and not l['coverage_gap']),
                           'p50_min': round(T.pct([l['awake'] for l in lats if l['replier'] == p and not l['coverage_gap']], .5) / 60, 1),
                           'p90_min': round(thr[p] / 60, 1)} for p in thr},
           'cross_platform_turns': sum(1 for l in lats if l['cross_platform']),
           'coverage_gaps': [(fmt(a, people['P']), fmt(b, people['P']), round((b - a) / 86400, 1)) for a, b in holes],
           'silences': [{'replier': e['replier'], 'from': fmt(e['from'], people[e['replier']]), 'to': fmt(e['to'], people[e['replier']]),
                         'raw_h': round(e['raw'] / 3600, 1), 'awake_h': round(e['awake'] / 3600, 1), 'cross_platform': e['cross_platform']}
                        for e in sorted(ev, key=lambda e: -e['awake'])],
           'dyad_gaps_days': [(str(a), str(b), n) for a, b, n in gaps]}
    json.dump(res, open(os.path.join(out, 'm0_metrics.json'), 'w'), ensure_ascii=False, indent=1)
    write_report(c, res, out, people)
    return res

def fmt(ts, tz):
    return dt.datetime.fromtimestamp(ts, dt.UTC).astimezone(T.ZoneInfo(tz)).strftime('%Y-%m-%d %H:%M')

def write_report(c, res, out, people):
    L = ['# RELIC M0 健康报告（合成数据）', '']
    L.append('## 来源')
    for sid, kind, path, owner, note in c.execute("SELECT * FROM source"):
        L.append(f'- [{sid}] {kind} `{path}` owner={owner} {note or ""}')
    L += ['', '## 对话线程', '| thread | 平台 | 状态 | 条数 | 起 | 止 | 备注 |', '|---|---|---|---|---|---|---|']
    for r in c.execute("""SELECT t.id,t.kind,t.status,count(*),date(min(ts),'unixepoch'),date(max(ts),'unixepoch'),coalesce(t.note,'')
                          FROM message m JOIN thread t ON t.id=m.thread_id GROUP BY t.id ORDER BY t.status,count(*) DESC"""):
        L.append('| ' + ' | '.join(str(x).replace('|', '/') for x in r) + ' |')
    L += ['', '## 格式问题']
    for code, n, det in c.execute("SELECT code,count(*),min(detail) FROM problem GROUP BY code"):
        L.append(f'- {code} ×{n}: {det}')
    L += ['', '## 作息推断（本地时区）']
    for p, s in res['sleep'].items():
        L.append(f"- {p} ({s['tz']}): 全期睡眠窗 {s['window']}，窗内消息占比 {s['share']:.1%}，样本 {s['n']}，置信 {s['confidence']}" + ('' if s['night_plausible'] else ' ⚠️不像夜间睡眠'))
        for m, w in res['sleep_monthly'][p].items():
            note = '' if w['night_plausible'] else ' ⚠️不像夜间睡眠，时区/所在地可能不对'
            if w.get('flag') == 'short_night': note += ' ⚠️夜间安静段不足5小时（睡得极少，或数据时间戳有问题）'
            L.append(f"  - {m}: {w['window']} (n={w['n']}){note}")
    L += ['', '## 回复延迟（只计回复方清醒时间）']
    for p, s in res['latency'].items():
        L.append(f"- {p} 回复: n={s['n']} 中位 {s['p50_min']} 分钟，P90 {s['p90_min']} 分钟")
    L += ['', '## 沉默事件（超过本人 P90，前 15 条，按清醒小时排序）', '| 沉默方 | 从 | 到（沉默方本地时间） | 自然小时 | 清醒小时 | 跨平台 |', '|---|---|---|---|---|---|']
    for e in res['silences'][:15]:
        L.append(f"| {e['replier']} | {e['from']} | {e['to']} | {e['raw_h']} | {e['awake_h']} | {'是' if e['cross_platform'] else ''} |")
    L.append(f"\n共 {len(res['silences'])} 条（P {sum(1 for e in res['silences'] if e['replier']=='P')} / H {sum(1 for e in res['silences'] if e['replier']=='H')}）")
    L += ['', f"跨平台接话（上一句在A平台、回复在B平台）: {res['cross_platform_turns']} 次", '', '## 导出缺口（自动≥阈值天数 + 用户确认；不算沉默；用户确认的真实沉默不在此列）']
    for a, b, n in res['coverage_gaps']:
        L.append(f'- {a} → {b}（{n} 天）')
    L += ['', '## 用户口述补充（非聊天原文，单独存 narrative 表）']
    for r in c.execute("SELECT id,window_from,window_to,event,source,confidence,known_at FROM narrative"):
        L.append(f'- {r[0]} [{r[1]} ~ {r[2]}] {r[3]}（来源 {r[4]}，置信 {r[5]}，获知于 {r[6]}）')
    L += ['', '## 双人记录空档（>3 天无任何消息，洛杉矶日历）']
    for a, b, n in res['dyad_gaps_days']:
        L.append(f'- {a} → {b}：空 {n} 天')
    open(os.path.join(out, 'm0_health.md'), 'w').write('\n'.join(L) + '\n')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', required=True); ap.add_argument('--config', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('srcs', nargs='+')
    a = ap.parse_args()
    r = run(a.db, a.config, a.out, a.srcs)
    print(json.dumps({k: r[k] for k in ('sleep', 'latency')}, ensure_ascii=False, indent=1))
