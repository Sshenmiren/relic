#!/usr/bin/env python3
"""RELIC M0 — one command: ingest → time engine → data health report. No LLM.

Usage: python m0.py CASE_DIR        (CASE_DIR holds people.yaml, sources.yaml, optional profile.yaml,
       threads.yaml (per-thread roles), narratives.yaml|json (user recollections), third_parties.yaml (alias table),
       coverage.yaml (suspect_gap_days / coverage_gaps / confirmed_real_silence; may also live in people.yaml))
Writes CASE_DIR/relic.db, CASE_DIR/out/timeline.json, CASE_DIR/out/m0_report.md
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingest import ingest, load_narratives  # noqa: E402
from timeline import alias_mentions, compute, load, mentions  # noqa: E402

ROLE = {"me": "你", "target": "TA"}
ENDED = {"reply": "对方回了", "waiting side started a new conversation": "等的人隔天另起了话题",
         "ongoing (数据截止时仍未回)": "数据截止仍未回"}


def load_profile(case, db):
    """User-provided profile. Stored as claims with source=user_provided and NO known_at: until M1 links an item
    to a chat message, backtests at any earlier cutoff must not use it (we do not know when you learned it)."""
    p = case / "profile.yaml"
    if not p.exists():
        return 0
    items = yaml.safe_load(p.read_text(encoding="utf-8")) or []
    if isinstance(items, dict):
        items = [{"field": k, "value": v} for k, v in items.items()]
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE IF NOT EXISTS profile_items (id INTEGER PRIMARY KEY, field TEXT, value TEXT, "
                "note TEXT, source TEXT DEFAULT 'user_provided', known_at TEXT, linked_msg_ids TEXT)")
    con.execute("DELETE FROM profile_items")
    for it in items:
        con.execute("INSERT INTO profile_items(field,value,note) VALUES(?,?,?)",
                    (str(it.get("field")), json.dumps(it.get("value"), ensure_ascii=False), it.get("note")))
    con.commit()
    con.close()
    return len(items)


def read_any(case, *names):
    for n in names:
        f = case / n
        if f.exists():
            raw = f.read_text(encoding="utf-8")
            return json.loads(raw) if n.endswith(".json") else yaml.safe_load(raw)
    return None


def db_rows(db, sql):
    con = sqlite3.connect(db)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def fmt_hours(hs):
    if not hs:
        return "—"
    hs = sorted(hs)
    runs, cur = [], [hs[0]]
    for h in hs[1:]:
        if h == cur[-1] + 1:
            cur.append(h)
        else:
            runs.append(cur)
            cur = [h]
    runs.append(cur)
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][-1] == 23:
        runs = [runs[-1] + runs[0]] + runs[1:-1]
    return "、".join(f"{r[0]:02d}:00–{(r[-1] + 1) % 24:02d}:00" for r in runs)


def report(T, M, ing, n_profile, case, X=None):
    X = X or {}
    L = []
    P = T["period"]
    L.append("# RELIC M0 数据体检\n")
    L.append("## 1. 数据概况")
    L.append(f"- 时间范围：{P['first_utc'][:10]} → {P['last_utc'][:10]}（{P['days']} 天）")
    L.append(f"- 直接聊天：{T['n_direct_msgs']} 条；按平台 {P['by_platform']}；按人 你 {P['by_role'].get('me', 0)} / TA {P['by_role'].get('target', 0)}")
    for r in ing:
        warn = f"，⚠ {r['unknown_senders_in_direct']} 条认不出是谁发的（检查 people.yaml 的名字，或在 threads.yaml 里给线程指定角色）" if r["unknown_senders_in_direct"] else ""
        extra = ""
        if r.get("format"):
            extra += f"，格式 {r['format']}"
        if r.get("owner"):
            extra += f"，导出所有者 {r['owner']}"
        if r.get("skipped_media"):
            extra += f"，跳过媒体/非消息文件 {r['skipped_media']} 个（未打开）"
        if r.get("wx_duplicates"):
            extra += f"，serverId 重复丢弃 {r['wx_duplicates']} 条"
        if r.get("system_messages"):
            extra += f"，系统消息 {r['system_messages']} 条（撤回/打招呼提示等，不算任何人的发言）"
        L.append(f"- `{r['path']}`：解析 {r['parsed']}，入库 {r['inserted']}，重复 {r['duplicates']}{extra}{warn}")
    if T.get("n_excluded_thread_msgs"):
        L.append(f"- 已入库但不计入双人指标的线程消息（垃圾 / 用户排除）：{T['n_excluded_thread_msgs']} 条，见第 7 节")
    probs = X.get("problems") or []
    if probs:
        L.append("- 格式问题：" + "；".join(f"{c}×{n}（{d}）" for c, n, d in probs))
    L.append(f"- 第三方聊天：{M['third_party_msgs']} 条，其中疑似提到 TA 的 {M['hits']} 条 {M['by_strength']}")
    L.append(f"- 用户提供的资料：{n_profile} 项（在 M1 找到聊天出处之前，回测不会使用）")
    gaps = []
    d = T["daily_target_calendar"]
    from datetime import date
    for a, b in zip(d, d[1:]):
        g = (date.fromisoformat(b["date"]) - date.fromisoformat(a["date"])).days
        if g > 3:
            gaps.append(f"{a['date']} → {b['date']}（{g} 天没消息）")
    if gaps:
        L.append("- 断档：" + "；".join(gaps[:6]) + "。是真的没聊，还是导出缺了？请确认。")

    L.append("\n## 2. 时区与作息（全部从数据推出来，不是预设）")
    L.append(f"- 你：{T['tz']['me']}；TA：{T['tz']['target']}；期间出现过的时差：{', '.join(f'{x:g}' for x in T['tz_gap_hours_seen'])} 小时"
             + ("（夏令时切换，已逐条按真实时区换算）" if len(T["tz_gap_hours_seen"]) > 1 else ""))
    for r in ("me", "target"):
        a = T["awake"][r]
        src = "从数据推出" if a["inferred"] else "⚠ 数据太少，用的是通用作息"
        L.append(f"- {ROLE[r]}的睡眠时段（{ROLE[r]}当地时间）：{fmt_hours(a['sleep_block'])}；"
                 f"醒后第一小时也不计入回复时长；{src}")
    for r in ("me", "target"):
        for per in T.get("tz_periods", {}).get(r, []):
            L.append(f"- {ROLE[r]}的时区区间：{per['from']} → {per['to']} 在 {per['tz']}（其余时间 {T['tz'][r]}）；睡眠、醒着时长都按这个换算")
    L.append(f"- 两人都醒着的时段（按你的当地时间）：{fmt_hours(T['overlap_hours_me_local'])}")
    L.append("\n逐月睡眠（该月消息 ≥80 条才单独推，否则用全期；夜间合理性：睡眠中点须在 23:00–09:00）：")
    for r in ("me", "target"):
        a = T["awake"][r]
        L.append(f"- {ROLE[r]}（当地时间）：全期睡眠块 {fmt_hours(a['sleep_block'])}"
                 f"（{'来自活跃分布' if a.get('sleep_source') == 'awake_profile' else '活跃分布不像夜间，改用夜间最安静窗口'}）"
                 + (f"；最安静窗口 {a['hist_window']['window']}" if a.get("hist_window") else ""))
        for row in a["monthly_summary"]:
            tag = "" if row["source"] == "monthly" else "（样本少，用全期）"
            L.append(f"  - {row['month']}：{fmt_hours(row['sleep_block'])}"
                     + (f"，最安静 {row['window']}" if row.get("window") else "") + f"，n={row['n_msgs']}{tag}"
                     + (f" ⚠ {row['flag']}" if row.get("flag") else ""))
        for w in a["sleep_warnings"]:
            if w["code"] != "thin_month":
                L.append(f"  - ⚠ {ROLE[r]} {w['month']} {w['code']}：{w['detail']}")

    L.append("\n## 3. 回复速度（只算回复方醒着的时间）")
    for r in ("me", "target"):
        x = T["latency"][r]
        if x["n"]:
            L.append(f"- {ROLE[r]}：中位 {x['median_awake_min']:.0f} 分钟（醒着的时间）/ {x['median_wall_min']:.0f} 分钟（实际时间）；"
                     f"90% 分位 {x['p90_awake_min']:.0f} 分钟 → {ROLE[r]}的'沉默'门槛 = 醒着超过 {x['silence_threshold_awake_min']:.0f} 分钟没回")
    mt = T["mirroring_target"]
    L.append(f"- TA 会不会跟着你的速度变：{mt['reading']}" + (f"（n={mt['n']}，ρ={mt['spearman']}，p={mt['p']}）" if "spearman" in mt else ""))

    L.append("\n## 4. 沉默（双向）")
    for r in ("target", "me"):
        s = T["silence_summary"][r]
        L.append(f"- {ROLE[r]}沉默 {s['n']} 次（每收到 100 段消息 {s['per_100_turns_received']} 次）；怎么结束的：{ {ENDED.get(k, k): v for k, v in s['ended_by'].items()} }；"
                 f"其中对方没忍住又发消息的 {s['other_side_gave_in']} 次")
    top = sorted(T["silences"], key=lambda e: -e["awake_hours"])[:12]
    if top:
        L.append("\n最长的几次（醒着的时长排序）：\n")
        L.append("| 谁沉默 | 开始（等的人当地） | 开始（沉默方当地） | 实际时长 | 醒着时长 | 怎么结束 | 期间对方又发 |")
        L.append("|---|---|---|---|---|---|---|")
        for e in top:
            L.append(f"| {ROLE[e['silent']]} | {e['start_local_waiting']} | {e['start_local_silent']} | {e['wall_hours']:.1f}h | "
                     f"{e['awake_hours']:.1f}h | {ENDED.get(e['ended_by'], e['ended_by'])} | {e['waiting_side_texted_again']} |")
        L.append("\n（消息 id 在 timeline.json 里，M1 会结合内容判断每次沉默的语境）")

    L.append("\n## 5. 谁在推动")
    S = T["sessions"]
    L.append(f"- 对话段 {S['n']} 个；发起：{ {ROLE[k]: v for k, v in S['initiated_by'].items()} }；"
             f"最后一句是谁：{ {ROLE[k]: v for k, v in S['ender'].items()} }")
    L.append(f"- 连发：{ {ROLE[k]: v for k, v in T['double_texts'].items()} }；撤回：{ {ROLE[k]: v for k, v in T['recalls'].items()} }")
    calls = T["calls"]
    if calls:
        tot = sum(c["secs"] or 0 for c in calls) / 60
        L.append(f"- 通话记录 {len(calls)} 条，可识别时长合计 {tot:.0f} 分钟；发起：{ {ROLE[k]: sum(c['by'] == k for c in calls) for k in ('me', 'target')} }")
    if T["platform_switches"]:
        L.append(f"- 换平台 {len(T['platform_switches'])} 次；第一次：{T['platform_switches'][0]['utc'][:16]} 由{ROLE[T['platform_switches'][0]['by']]}从 "
                 f"{T['platform_switches'][0]['from']} 换到 {T['platform_switches'][0]['to']}")

    L.append("\n## 6. 需要你确认的")
    if T["coverage"]["auto"]:
        L.append(f"- 自动判定的导出缺口（≥{T['coverage']['suspect_gap_days']:g} 天无消息，见第 8 节）里，有哪些其实是真的没聊？"
                 "是的话在 people.yaml 的 `confirmed_real_silence` 里写上，它们就会算沉默。")
    if X.get("unclassified"):
        L.append(f"- {len(X['unclassified'])} 个线程没分类（第 7 节），在 threads.yaml 里写 role: target / other / spam / exclude。")
    L.append("- 上面推出来的作息对不对？（不对的话，在 people.yaml 里写 `sleep_hours: [1,2,...]` 覆盖）")
    L.append("- 断档期是真的没聊吗？")
    L.append("- 第三方聊天里'疑似提到 TA'的命中，M1 会逐条确认指代，代词类命中默认低置信度。")
    L.append("\n## 7. 线程分类（每个对话线程的角色）")
    th = X.get("threads") or []
    if th:
        L.append("| 线程 | 平台 | 角色 | 依据 | 置信 | 条数 | 对方显示名 | 证据 |")
        L.append("|---|---|---|---|---|---|---|---|")
        for plat, cid, role, how, conf, n, cp, ev, handle in th:
            flag = {"target": "计入双人指标", "other": "第三方聊天", "spam": "排除（垃圾）", "exclude": "排除",
                    "unclassified": "⚠ 未分类"}[role]
            L.append(f"| {cid} | {plat} | {role}（{flag}） | {how} | {'' if conf is None else conf} | {n} | {cp or ''} | "
                     f"{(ev or '').replace('|', '/')[:90]}{' handle=' + handle if handle else ''} |")
        L.append("\n排除的线程仍然入库（可查），但不进入作息、回复速度、沉默、谁在推动等双人指标。")

    L.append("\n## 8. 导出缺口（不算沉默）与确认过的真实沉默")
    C = T["coverage"]
    L.append(f"- 自动识别：双人记录里连续 ≥{C['suspect_gap_days']:g} 天没有消息，先当作导出缺失（这段里的回复延迟不进入阈值，也不产生沉默事件）。")
    for g in C["auto"]:
        L.append(f"  - 自动：{g['from'][:16]} → {g['to'][:16]}（{g['days']} 天，UTC）")
    for g in C["declared"]:
        L.append(f"  - 用户声明缺口：{g['from'][:16]} → {g['to'][:16]}（{g['days']} 天，UTC）{g.get('evidence') or ''}")
    for g in C["confirmed_real_silence"]:
        L.append(f"  - 用户确认真实沉默（算沉默，不当缺口）：{g['from'][:10]} → {g['to_incl'][:10]}（{g['days']} 天）{g.get('evidence') or ''}"
                 f"；其中免于自动缺口判定的段 {sum(1 for h in C['suppressed_by_confirmed_silence'] if h['from'] >= g['from'] and h['to'] <= g['to'])} 个")
    if not (C["auto"] or C["declared"] or C["confirmed_real_silence"]):
        L.append("  - 无")

    L.append("\n## 9. 用户口述补充（导出里没有；不是聊天消息，单独存放，默认不进入推演）")
    nar = X.get("narratives") or []
    for i, w0, w1, ev, src, conf, ka, aud, cor, note in nar:
        L.append(f"- {i} [{w0} ~ {w1}] {ev}（来源 {src}，置信 {conf}，获知于 {ka}"
                 + (f"，对象 {aud}" if aud else "") + (f"，佐证 {cor}" if cor else "") + (f"；{note}" if note else "") + "）")
    if not nar:
        L.append("- 无")

    AM = X.get("alias_mentions") or {}
    if AM:
        L.append("\n## 10. 第三方别名表")
        L.append("| 人 | 别名 | 已确认 | 提到的消息数 | 备注 |")
        L.append("|---|---|---|---|---|")
        for pid, a in AM.items():
            L.append(f"| {pid}（{a['label'] or ''}） | {' / '.join(a['aliases'])} | {'是' if a['confirmed'] else '否'} | "
                     f"{a['n_msgs']} {a['by_chat_kind']} | {(a.get('evidence') or '')[:60]} |")

    L.append("\n## 局限")
    L.append("- 沉默只能从时间间隔推出来：微信没有已读回执，IG 导出里也未必有已读时间，所以'已读不回'和'没看到'分不开。")
    L.append("- 作息是按'这段聊天里的活跃'推的，TA 在别处忙不忙看不到。")
    return "\n".join(L) + "\n"


def main(argv=None):
    case = Path((argv or sys.argv[1:])[0]).resolve()
    people = yaml.safe_load((case / "people.yaml").read_text(encoding="utf-8"))
    sources = yaml.safe_load((case / "sources.yaml").read_text(encoding="utf-8"))
    cov = read_any(case, "coverage.yaml", "coverage.json")
    if cov:
        people.update(cov)
    tp = read_any(case, "third_parties.yaml", "third_parties.json")
    if tp:
        people["third_parties"] = {**(people.get("third_parties") or {}), **(tp.get("third_parties") or tp)}
    threads = read_any(case, "threads.yaml", "threads.json")
    nf = next((case / n for n in ("narratives.yaml", "narratives.json") if (case / n).exists()), None)
    narr = load_narratives(nf) if nf else None
    db = case / "relic.db"
    if db.exists():
        db.unlink()
    excl = read_any(case, "excluded_messages.yaml", "excluded_messages.json")
    ing = ingest(people, sources, db, case, threads, narr, excl)
    n_profile = load_profile(case, db)
    p2, msgs = load(db)
    T = compute(p2, msgs)
    M = mentions(p2, msgs)
    (case / "out").mkdir(exist_ok=True)
    json.dump({**T, "third_party": M, "alias_mentions": alias_mentions(p2, msgs)}, open(case / "out" / "timeline.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=str)
    X = {"problems": db_rows(db, "SELECT code,count(*),min(detail) FROM problems WHERE code!='wx_duplicate' GROUP BY code"),
         "threads": db_rows(db, "SELECT platform,chat_id,role,classified_by,confidence,n_msgs,counterpart_raw,evidence,handle "
                                "FROM threads ORDER BY role,n_msgs DESC"),
         "narratives": db_rows(db, "SELECT id,window_from,window_to,event,source,confidence,known_at,audience,corroboration,"
                                   "note FROM narratives ORDER BY window_from,id"),
         "alias_mentions": alias_mentions(p2, msgs)}
    X["unclassified"] = [t for t in X["threads"] if t[2] == "unclassified"]
    rep = report(T, M, ing, n_profile, case, X)
    (case / "out" / "m0_report.md").write_text(rep, encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    main()
