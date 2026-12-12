#!/usr/bin/env python3
"""RELIC M0 — time engine. LLMs have no sense of time, so everything temporal is computed here.

* every person has their own zone (optionally `tz_periods`: travel / relocation windows); DST handled per message
* sleep is inferred from each person's own sending pattern (not assumed 0–8), per calendar month
  (fallback to the whole period when a month has < 80 messages), with a night-plausibility check
* coverage gaps (export holes) are NOT silence: replies spanning them are left out of thresholds and events
* reply latency is measured in the responder's AWAKE time
* silence = a reply that is late relative to that person's own habit (awake-time latency above their p90),
  never the time zone gap or their night
* both directions: their silences and the user's silences, how each one ended, who broke it

Usage: python timeline.py --db relic.db --out timeline.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

from ingest import recall_by

DEFAULTS = {
    "turn_merge_sec": 180,          # same sender within 3 min = one turn
    "session_gap_h": 4,             # wall-clock gap that starts a new conversation
    "silence_quantile": 0.9,        # personal threshold
    "interject_sec": 45,            # X cuts into Y's burst (<=45s after Y, Y resumes <=45s later): overlap, not a reply
    "silence_floor_active_min": 30,
    "min_turns_for_profile": 40,
    "step_min": 10,                 # integration step for awake time
    "cap_days": 14,
    "run_split_h": 24,              # same side again after >24h unanswered = a new conversation, not a nudge
    "morning_grace_h": 1,           # first hour after the sleep block does not count (getting up)
    "month_min_msgs": 80,           # per-month sleep needs this many messages, else the overall profile is used
    "min_night_h": 2.5,             # shortest nocturnal quiet window accepted as sleep ("short_night")
    "suspect_gap_days": 7,          # a hole in the dyad this long is assumed to be an export gap, not silence
}

CLOSER = re.compile(r"(晚安|睡了|睡觉了|去睡|good ?night|\bgn\b|\bnight\b|bye|拜拜|88|先忙|去洗澡|下了|明天聊|ttyl)", re.I)
ACK = re.compile(r"^\s*(好+的?|嗯+|哦+|ok(ay)?|好吧|收到|行|可以|哈+|嘿+|lol|lmao|👌|👍|😂+|🤣+|❤️?|ok的)\s*[!！。.~～]*\s*$", re.I)
QUESTION = re.compile(r"[?？]\s*$|[吗呢嘛么]\s*[?？!！。~～]*\s*$|\b(what|why|how|when|where|who|do you|are you|did you|can you)\b", re.I)


def ts(s):
    return datetime.fromisoformat(s)


def load(db):
    con = sqlite3.connect(db)
    people = json.loads(con.execute("SELECT v FROM meta WHERE k='people'").fetchone()[0])
    rows = con.execute("SELECT id,platform,chat_kind,ts_utc,sender_role,type,text,call_secs,unsent,chat_id FROM messages "
                       "ORDER BY ts_utc,id").fetchall()
    con.close()
    keys = ["id", "platform", "chat_kind", "ts", "role", "type", "text", "call_secs", "unsent", "chat_id"]
    msgs = [dict(zip(keys, r)) for r in rows]
    for m in msgs:
        m["dt"] = ts(m["ts"])
    return people, msgs

# ------------------------------------------------------------------ per-person time zones (with tz_periods)
def parse_when(x, end=False):
    """YAML/JSON date or datetime -> aware UTC datetime. A bare date means the whole day (end=True: its last second
    is included, i.e. the day after, exclusive). Datetimes without an offset are read as UTC."""
    if isinstance(x, datetime):
        d = x
    elif isinstance(x, date):
        d = datetime(x.year, x.month, x.day) + (timedelta(days=1) if end else timedelta())
    else:
        sx = str(x).strip()
        d = datetime.fromisoformat(sx)
        if len(sx) <= 10:
            d = d + (timedelta(days=1) if end else timedelta())
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


class PersonTZ:
    """IANA zone of a person, plus optional tz_periods [{from, to, tz}] (inclusive dates, UTC day boundaries)."""

    def __init__(self, base, periods=()):
        self.base = base
        self.periods = sorted((parse_when(p["from"]), parse_when(p["to"], end=True), p["tz"]) for p in periods or [])
        self._zi = {}

    def name_at(self, dt):
        for a, b, z in self.periods:
            if a <= dt < b:
                return z
        return self.base

    def at(self, dt):
        n = self.name_at(dt)
        if n not in self._zi:
            self._zi[n] = ZoneInfo(n)
        return self._zi[n]

    def local(self, dt):
        return dt.astimezone(self.at(dt))

    def __str__(self):
        return self.base


def as_tz(tz):
    return tz if isinstance(tz, PersonTZ) else PersonTZ(tz)


# ------------------------------------------------------------------ night-plausible sleep window (histogram)
BIN_MIN = 15
NBINS = 24 * 60 // BIN_MIN


def _night(start_bin, len_bins):
    mid = (start_bin * BIN_MIN + len_bins * BIN_MIN / 2) % 1440
    return mid >= 23 * 60 or mid <= 9 * 60          # sleep midpoint between 23:00 and 09:00 local


def hist_sleep(local_times, max_share=0.03, min_h=5.0, max_h=10.0, min_night_h=2.5):
    """Longest circular window (min_h..max_h h) holding <= max_share of the messages. If it is not nocturnal,
    retry on nocturnal windows only, down to min_night_h (flag 'short_night' when < min_h): a daytime hole is more
    likely class/work than sleep. `local_times`: aware datetimes in the sender's own local time."""
    h = [0] * NBINS
    for t in local_times:
        h[(t.hour * 60 + t.minute) // BIN_MIN] += 1
    n = sum(h)
    if n == 0:
        return None

    def best_for(L, night_only):
        c = [(sum(h[(s + k) % NBINS] for k in range(L)), s) for s in range(NBINS)
             if not night_only or _night(s, L)]
        return min(c) if c else (n, 0)

    def search(lo_h, night_only):
        L = int(max_h * 60 // BIN_MIN)
        while L >= int(lo_h * 60 // BIN_MIN):
            cnt, s = best_for(L, night_only)
            if cnt / n <= max_share:
                return (s, L, cnt / n)
            L -= 1
        return None

    flag, pick = None, search(min_h, False)
    if pick is None or not _night(pick[0], pick[1]):
        alt = search(min_night_h, True)
        if alt:
            pick, flag = alt, ("short_night" if alt[1] * BIN_MIN < min_h * 60 else "night_preferred")
    if pick is None:
        L = 6 * 60 // BIN_MIN
        cnt, s = best_for(L, False)
        pick = (s, L, cnt / n)
    s, L, share = pick
    return {"start_min": s * BIN_MIN, "length_min": L * BIN_MIN, "share": round(share, 4), "n": n,
            "night_plausible": _night(s, L), "flag": flag}


def fmt_window(w):
    s = w["start_min"]
    e = (s + w["length_min"]) % 1440
    return f"{s // 60:02d}:{s % 60:02d}-{e // 60:02d}:{e % 60:02d}"


def window_hours(w):
    """Window -> ordered local hours (starting at its first hour) that it covers for >= 30 minutes."""
    cover, order = defaultdict(int), []
    for k in range(w["length_min"] // BIN_MIN):
        m = (w["start_min"] + k * BIN_MIN) % 1440
        cover[m // 60] += BIN_MIN
        if m // 60 not in order:
            order.append(m // 60)
    return [x for x in order if cover[x] >= 30]


def block_is_night(block):
    if not block:
        return False
    return _night(block[0] * 60 // BIN_MIN, len(block) * 60 // BIN_MIN)


def refine_sleep(prof, local_sends, min_night_h):
    """Night-plausibility check on the awake-profile sleep block. If the block is missing or not nocturnal, fall back
    to the best nocturnal quiet window from the message histogram (down to min_night_h, flagged short_night)."""
    hw = hist_sleep(local_sends, min_night_h=min_night_h) if local_sends else None
    prof["hist_window"] = ({**hw, "window": fmt_window(hw)} if hw else None)
    prof["sleep_source"], prof["flag"] = "awake_profile", None
    ok = block_is_night(prof["sleep_block"])
    if prof["inferred"] and not ok and hw and hw["night_plausible"]:
        blk = window_hours(hw)
        prof["sleep_block"], prof["wake_hour"] = blk, (blk[-1] + 1) % 24
        prof["weights"] = [min(w, 0.02) if h in blk else w for h, w in enumerate(prof["weights"])]
        prof["sleep_source"], prof["flag"], ok = "histogram_fallback", hw["flag"] or "night_fallback", True
    prof["night_plausible"] = ok if prof["inferred"] else None
    return prof


# ------------------------------------------------------------------ awake profile
GENERIC_AWAKE = [0.5, .15, .1, .1, .1, .1, .15, .4, .7, .9, .9, .9, .9, .9, .9, .9, .9, .9, .9, .9, .9, .9, .85, .7]


def awake_profile(sends, incoming, tz, min_n, prior_strength=2.0, quick_min=30, slow_min=60):
    """Per local hour weight in [0,1] ≈ P(awake & reachable).

    Message volume alone is confounded in a long-distance relationship: a person sends little during the
    hours their partner sleeps even if they are awake. So we count, per hour, DISTINCT DAYS of evidence:
      awake evidence: they sent something at that hour, or answered an incoming message within 30 min
      sleep evidence: a message came in at that hour and stayed unanswered for > 60 min
    and combine with a generic human schedule as a weak prior; thin hours fall back to the prior instead of
    being declared asleep. Caveat: an hour that is unanswered every single day (e.g. daily work block) will
    read as "unreachable", which is what we want — it is their schedule, not a silence toward you.
    sends: [utc dt]; incoming: [(utc dt received, minutes until their reply or None)]."""
    tz = as_tz(tz)
    aw, sl = defaultdict(set), defaultdict(set)
    for t in sends:
        lt = tz.local(t)
        aw[lt.hour].add(lt.date())
    for t, lat in incoming:
        lt = tz.local(t)
        if lat is not None and lat <= quick_min:
            aw[lt.hour].add(lt.date())
        elif lat is None or lat > slow_min:
            sl[lt.hour].add(lt.date())
    n = len(sends)
    w = []
    for h in range(24):
        a_, s_ = len(aw[h]), len(sl[h] - aw[h])
        p0 = GENERIC_AWAKE[h]
        w.append((a_ + prior_strength * p0) / (a_ + s_ + prior_strength))
    w = np.array(w)
    w = np.clip((np.roll(w, 1) + 2 * w + np.roll(w, -1)) / 4, 0.02, 1.0)
    low = [h for h in range(24) if w[h] < 0.5]
    block, best = [], []
    for start_h in range(24):  # longest circular run of low hours
        if w[start_h] < 0.5 and w[(start_h - 1) % 24] >= 0.5:
            run_ = []
            h = start_h
            while w[h % 24] < 0.5 and len(run_) < 24:
                run_.append(h % 24)
                h += 1
            if len(run_) > len(best):
                best = run_
    block = best if len(best) >= 4 else []
    return {"weights": [round(float(x), 3) for x in w], "n": n, "inferred": n >= min_n,
            "sleep_block": block, "wake_hour": (block[-1] + 1) % 24 if block else None,
            "sleep_hours": [h for h in range(24) if w[h] < 0.35],
            "evidence_days": {"awake": {h: len(aw[h]) for h in range(24)}, "asleep": {h: len(sl[h] - aw[h]) for h in range(24)}}}


_OFF = {}


def _off_hours(p, grace_h):
    k = (id(p), grace_h)
    if k not in _OFF:
        off = set(p.get("sleep_block") or [])
        if off and p.get("wake_hour") is not None:
            off |= {(p["wake_hour"] + g) % 24 for g in range(grace_h)}
        _OFF[k] = (p, off)      # keep p alive so id() stays unique
    return _OFF[k][1]


def awake_seconds(start, end, prof, tz, step_min, cap_days, grace_h=1):
    """Awake-weighted seconds in [start, end]. The sleep block and the first `grace_h` hours after waking count 0.
    The profile of the local calendar month is used when prof has one (prof["monthly"]), else the overall one."""
    if end <= start:
        return 0.0
    end = min(end, start + timedelta(days=cap_days))
    tz, step = as_tz(tz), timedelta(minutes=step_min)
    monthly = prof.get("monthly") or {}
    total, cur = 0.0, start
    while cur < end:
        nxt = min(end, cur + step)
        lt = tz.local(cur)
        p = monthly.get(lt.strftime("%Y-%m"), prof) if monthly else prof
        total += 0.0 if lt.hour in _off_hours(p, grace_h) else (nxt - cur).total_seconds() * p["weights"][lt.hour]
        cur = nxt
    return total


# ------------------------------------------------------------------ turns
def build_turns(msgs, merge_sec):
    turns = []
    for m in msgs:
        if m["type"] in ("system",):
            continue
        if turns and turns[-1]["role"] == m["role"] and (m["dt"] - turns[-1]["end"]).total_seconds() <= merge_sec:
            t = turns[-1]
            t["end"], t["msg_ids"] = m["dt"], t["msg_ids"] + [m["id"]]
            t["texts"].append(m["text"] or "")
            t["types"].add(m["type"])
            t["platforms"].add(m["platform"])
        else:
            turns.append({"role": m["role"], "start": m["dt"], "end": m["dt"], "msg_ids": [m["id"]],
                          "texts": [m["text"] or ""], "types": {m["type"]}, "platforms": {m["platform"]}})
    return turns


def expectation(turn):
    """Does this turn normally call for a reply? high (question) / normal / low (closer, bare ack, sticker)."""
    last = turn["texts"][-1].strip()
    if CLOSER.search(last):
        return "low"
    if QUESTION.search(last) or any(QUESTION.search(x) for x in turn["texts"][-2:]):
        return "high"
    if ACK.match(last) or turn["types"] <= {"sticker", "image"}:
        return "low"
    return "normal"


def local(dt, tz):
    return as_tz(tz).local(dt).strftime("%Y-%m-%d %a %H:%M")


def coverage_holes(times, people, cfg):
    """Dyad holes that must NOT be read as silence.
    auto: consecutive dyad messages >= suspect_gap_days apart (export probably lacks that stretch), unless the user
          confirmed that window as real silence (confirmed_real_silence: those ARE silence, nothing is suppressed);
    declared: coverage_gaps the user listed (e.g. "that conversation was never exported").
    Windows are {from, to}; a bare date is the whole day, datetimes without offset are UTC.
    Returns ([(start, end)], report dict)."""
    thr = float(people.get("suspect_gap_days", cfg["suspect_gap_days"]))
    real = [(parse_when(g["from"]), parse_when(g["to"], True), g) for g in people.get("confirmed_real_silence") or []]
    ts_ = sorted(times)
    auto, suppressed = [], []
    for a, b in zip(ts_, ts_[1:]):
        if (b - a).total_seconds() >= thr * 86400:
            (suppressed if any(rs <= a and b <= re_ for rs, re_, _g in real) else auto).append((a, b))
    declared = [(parse_when(g["from"]), parse_when(g["to"], True), g) for g in people.get("coverage_gaps") or []]
    iso = lambda a, b, **k: {"from": a.isoformat(), "to": b.isoformat(), "to_incl": (b - timedelta(seconds=1)).isoformat(),
                             "days": round((b - a).total_seconds() / 86400, 1), **k}
    cov = {"suspect_gap_days": thr,
           "auto": [iso(a, b) for a, b in auto],
           "declared": [iso(a, b, evidence=g.get("evidence")) for a, b, g in declared],
           "confirmed_real_silence": [iso(a, b, evidence=g.get("evidence")) for a, b, g in real],
           "suppressed_by_confirmed_silence": [iso(a, b) for a, b in suppressed]}
    return auto + [(a, b) for a, b, _g in declared], cov


# ------------------------------------------------------------------ main computation
def compute(people, msgs, cfg=None):
    cfg = {**DEFAULTS, **(cfg or {})}
    tz = {r: PersonTZ(people[r]["tz"], people[r].get("tz_periods")) for r in ("me", "target")}
    # only the dyad: chat_kind direct (threads classified spam / exclude / other are not), and real speech by me/target
    direct = [m for m in msgs if m["chat_kind"] == "direct" and m["role"] in ("me", "target")]
    out = {"tz": {r: tz[r].base for r in tz},
           "tz_periods": {r: [{"from": str(a.date()), "to": str((b - timedelta(days=1)).date()), "tz": z}
                              for a, b, z in tz[r].periods] for r in tz},
           "n_direct_msgs": len(direct),
           "system_messages_ignored": sum(1 for m in msgs if m["chat_kind"] == "direct" and m["role"] == "system"),
           "n_excluded_thread_msgs": sum(1 for m in msgs if m["chat_kind"] == "excluded")}
    if not direct:
        out["error"] = "no direct messages with roles me/target — check people.yaml names"
        return out
    turns = build_turns(direct, cfg["turn_merge_sec"])
    end_of_data = turns[-1]["end"]
    holes, cov = coverage_holes([m["dt"] for m in direct], people, cfg)
    out["coverage"] = cov

    def in_hole(t0, t1):
        return any(t0 < ge and gs < t1 for gs, ge in holes)

    def incoming_for(r):
        out_ = []
        for k, t in enumerate(turns):
            if t["role"] == r or expectation(t) == "low":
                continue
            nxt = next((u for u in turns[k + 1:] if u["role"] == r), None)
            if in_hole(t["end"], nxt["start"] if nxt else end_of_data):
                continue   # unanswered because the export has a hole there: no evidence of sleep
            out_.append((t["end"], (nxt["start"] - t["end"]).total_seconds() / 60 if nxt else None))
        return out_

    def month(r, t):
        return tz[r].local(t).strftime("%Y-%m")

    prof = {}
    for r in ("me", "target"):
        sends = [t["start"] for t in turns if t["role"] == r]
        inc = incoming_for(r)
        mdt = [m["dt"] for m in direct if m["role"] == r]
        p = awake_profile(sends, inc, tz[r], cfg["min_turns_for_profile"])
        refine_sleep(p, [tz[r].local(t) for t in mdt], cfg["min_night_h"])
        warns, summary, monthly = [], [], {}
        if p["inferred"] and not p["night_plausible"]:
            warns.append({"month": "overall", "code": "not_night",
                          "detail": "找不到夜间安静窗口，作息可能不对（时区？倒班？）"})
        if p["flag"] == "short_night":
            warns.append({"month": "overall", "code": "short_night",
                          "detail": f"夜间最安静的窗口只有 {fmt_window(p['hist_window'])}（不足 5 小时）"})
        n_by = Counter(month(r, t) for t in mdt)
        for mo in sorted(n_by):
            row = {"month": mo, "n_msgs": n_by[mo], "source": "overall_fallback"}
            if n_by[mo] >= cfg["month_min_msgs"]:
                mp = awake_profile([t for t in sends if month(r, t) == mo],
                                   [(t, lt) for t, lt in inc if month(r, t) == mo], tz[r],
                                   cfg["min_turns_for_profile"] // 2)
                refine_sleep(mp, [tz[r].local(t) for t in mdt if month(r, t) == mo], cfg["min_night_h"])
                if mp["inferred"]:
                    monthly[mo] = mp
                    row.update(source="monthly", sleep_block=mp["sleep_block"], flag=mp["flag"],
                               sleep_source=mp["sleep_source"], night_plausible=mp["night_plausible"],
                               window=fmt_window(mp["hist_window"]) if mp["hist_window"] else None)
                    if not mp["night_plausible"]:
                        warns.append({"month": mo, "code": "not_night",
                                      "detail": "该月找不到夜间安静窗口，时区或所在地可能不对"})
                    elif mp["flag"] == "short_night":
                        warns.append({"month": mo, "code": "short_night",
                                      "detail": f"夜间最安静的窗口只有 {row['window']}（不足 5 小时）：睡得极少，或时间戳有问题"})
                    elif mp["sleep_source"] == "histogram_fallback":
                        warns.append({"month": mo, "code": "night_fallback",
                                      "detail": f"活跃分布给出的睡眠块不像夜间，改用最安静窗口 {row['window']}"})
            if row["source"] != "monthly":
                row.update(sleep_block=p["sleep_block"], flag=None, sleep_source=p["sleep_source"],
                           night_plausible=p["night_plausible"], window=None)
                warns.append({"month": mo, "code": "thin_month",
                              "detail": f"只有 {n_by[mo]} 条消息（< {cfg['month_min_msgs']}），用全期作息"})
            summary.append(row)
        p["monthly"], p["monthly_summary"], p["sleep_warnings"] = monthly, summary, warns
        prof[r] = p
    for r in ("me", "target"):  # user override wins over inference
        if people[r].get("sleep_hours"):
            sh = [int(h) % 24 for h in people[r]["sleep_hours"]]
            for q in [prof[r]] + list(prof[r]["monthly"].values()):
                q["sleep_block"], q["wake_hour"] = sh, (sh[-1] + 1) % 24
                q["weights"] = [0.02 if h in sh else w for h, w in enumerate(q["weights"])]
                q["inferred"] = "user_override"
    out["awake"] = prof
    # offsets over the period (DST and tz_periods visible here)
    offs = sorted({(tz["target"].local(m["dt"]).utcoffset() - tz["me"].local(m["dt"]).utcoffset()).total_seconds() / 3600
                   for m in direct})
    out["tz_gap_hours_seen"] = offs
    both = [round(prof["me"]["weights"][h_me] * prof["target"]["weights"][(h_me + int(offs[-1])) % 24], 2)
            for h_me in range(24)]
    out["overlap_hours_me_local"] = [h for h in range(24) if both[h] >= 0.35]

    # reply events. People split one sentence over several messages, and the other side often cuts in mid-burst.
    # A turn that starts <= interject_sec after the other side and is followed by the other side again within
    # interject_sec is an interjection: both the interjection and the resumption are flagged overlap and kept out
    # of latency quantiles / mirroring (they measure typing overlap, not reply speed).
    isec = cfg["interject_sec"]
    inter = set()
    for i in range(1, len(turns) - 1):
        a, b, c = turns[i - 1], turns[i], turns[i + 1]
        if (a["role"] == c["role"] != b["role"] and (b["start"] - a["end"]).total_seconds() <= isec
                and (c["start"] - b["end"]).total_seconds() <= isec):
            inter.add(i)
    replies = []
    for i in range(1, len(turns)):
        a, b = turns[i - 1], turns[i]
        if a["role"] == b["role"]:
            continue
        resp = b["role"]
        wall = (b["start"] - a["end"]).total_seconds()
        act = awake_seconds(a["end"], b["start"], prof[resp], tz[resp], cfg["step_min"], cfg["cap_days"], cfg["morning_grace_h"])
        replies.append({"i": i, "responder": resp, "wall_s": wall, "awake_s": act, "exp": expectation(a),
                        "coverage_gap": in_hole(a["end"], b["start"]), "overlap": i in inter or (i - 1) in inter,
                        "sent_local_sender": local(a["end"], tz[a["role"]]),
                        "sent_local_responder": local(a["end"], tz[resp])})
    lat = {}
    for r in ("me", "target"):
        ok = [x for x in replies if x["responder"] == r and x["exp"] != "low" and not x["coverage_gap"] and not x["overlap"]]
        xs = np.array([x["awake_s"] for x in ok]) / 60
        if xs.size:
            thr = max(cfg["silence_floor_active_min"], float(np.quantile(xs, cfg["silence_quantile"])))
            lat[r] = {"n": int(xs.size), "median_awake_min": float(np.median(xs)),
                      "p75_awake_min": float(np.quantile(xs, .75)), "p90_awake_min": float(np.quantile(xs, .9)),
                      "silence_threshold_awake_min": thr,
                      "median_wall_min": float(np.median([x["wall_s"] for x in ok]) / 60)}
        else:
            lat[r] = {"n": 0, "silence_threshold_awake_min": cfg["silence_floor_active_min"] * 4}
    out["latency"] = lat
    out["overlap"] = {"interjection_turns": len(inter), "reply_events": len(replies),
                      "overlap_reply_events": sum(1 for x in replies if x["overlap"])}

    # silence events (both directions). Unit = a run of consecutive turns by one side, up to the other's reply.
    sil = []
    i = 0
    while i < len(turns):
        j = i
        while (j + 1 < len(turns) and turns[j + 1]["role"] == turns[i]["role"] and
               (turns[j + 1]["start"] - turns[j]["end"]).total_seconds() <= cfg["run_split_h"] * 3600):
            j += 1
        run, waiting = turns[i:j + 1], turns[i]["role"]
        other = "target" if waiting == "me" else "me"
        due = next((t for t in run if expectation(t) != "low"), None)  # first turn that calls for a reply
        if due is not None:
            nxt = turns[j + 1] if j + 1 < len(turns) else None
            reply = nxt if nxt is not None and nxt["role"] == other else None
            moved_on = nxt is not None and nxt["role"] == waiting
            resp_at = nxt["start"] if nxt is not None else end_of_data
            thr = lat[other]["silence_threshold_awake_min"] * 60
            aw = lambda t: awake_seconds(due["end"], t, prof[other], tz[other], cfg["step_min"], cfg["cap_days"], cfg["morning_grace_h"])
            act = aw(resp_at)
            if act > thr and not in_hole(due["end"], resp_at):   # a coverage hole is not silence
                later = [t for t in run if t["start"] > due["end"]]
                gave_in = next((t for t in later if aw(t["start"]) > thr), None)
                sil.append({
                    "silent": other, "waiting": waiting, "expectation": expectation(due),
                    "start_utc": due["end"].isoformat(), "msg_ids": due["msg_ids"][-3:],
                    "start_local_waiting": local(due["end"], tz[waiting]),
                    "start_local_silent": local(due["end"], tz[other]),
                    "wall_hours": round((resp_at - due["end"]).total_seconds() / 3600, 2),
                    "awake_hours": round(act / 3600, 2), "threshold_awake_hours": round(thr / 3600, 2),
                    "ended_by": "reply" if reply else ("waiting side started a new conversation" if moved_on
                                                       else "ongoing (数据截止时仍未回)"),
                    "end_msg_ids": nxt["msg_ids"][:2] if nxt is not None else [],
                    "waiting_side_texted_again": len(later),
                    "waiting_side_gave_in_after_hours": round(aw(gave_in["start"]) / 3600, 2) if gave_in else None,
                })
        i = j + 1
    out["silences"] = sil
    out["silence_summary"] = {r: {"n": sum(s["silent"] == r for s in sil),
                                  "per_100_turns_received": round(100 * sum(s["silent"] == r for s in sil) /
                                                                  max(1, sum(t["role"] != r for t in turns)), 1),
                                  "ended_by": dict(Counter(s["ended_by"] for s in sil if s["silent"] == r)),
                                  "other_side_gave_in": sum(1 for s in sil if s["silent"] == r
                                                            and s["waiting_side_gave_in_after_hours"] is not None)}
                              for r in ("me", "target")}

    # mirroring: does B's next latency track A's last latency?
    pairs = [(replies[k - 1]["awake_s"], replies[k]["awake_s"]) for k in range(1, len(replies))
             if replies[k - 1]["responder"] != replies[k]["responder"] and replies[k]["responder"] == "target"
             and not replies[k]["coverage_gap"] and not replies[k - 1]["coverage_gap"]
             and not replies[k]["overlap"] and not replies[k - 1]["overlap"]]
    if len(pairs) >= 15:
        from scipy.stats import spearmanr
        rho, p = spearmanr([x for x, _ in pairs], [y for _, y in pairs])
        out["mirroring_target"] = {"n": len(pairs), "spearman": round(float(rho), 3), "p": round(float(p), 4),
                                   "reading": "TA 的回复速度会跟着你的速度变" if p < 0.05 and rho > 0.2 else "看不出跟随"}
    else:
        out["mirroring_target"] = {"n": len(pairs), "reading": "样本太少"}

    # sessions / initiation
    sess, cur = [], None
    for t in turns:
        if cur is None or (t["start"] - cur["end"]).total_seconds() > cfg["session_gap_h"] * 3600:
            cur = {"start": t["start"], "end": t["end"], "initiator": t["role"], "turns": 0, "msgs": 0,
                   "init_local": local(t["start"], tz[t["role"]])}
            sess.append(cur)
        cur["end"], cur["turns"], cur["msgs"] = t["end"], cur["turns"] + 1, cur["msgs"] + len(t["msg_ids"])
    out["sessions"] = {"n": len(sess), "initiated_by": dict(Counter(s["initiator"] for s in sess)),
                       "median_msgs": float(np.median([s["msgs"] for s in sess])),
                       "ender": dict(Counter(turns[[k for k, t in enumerate(turns) if t["end"] == s["end"]][0]]["role"]
                                             for s in sess))}

    # double texts, calls, platform switches
    out["double_texts"] = dict(Counter(turns[k]["role"] for k in range(1, len(turns))
                                       if turns[k]["role"] == turns[k - 1]["role"]))
    calls = [m for m in direct if m["type"] == "call"]
    out["calls"] = [{"utc": m["ts"], "by": m["role"], "secs": m["call_secs"], "text": (m["text"] or "")[:40],
                     "local_me": local(m["dt"], tz["me"]), "local_target": local(m["dt"], tz["target"])} for m in calls]
    sw, prev = [], None
    for m in direct:
        if prev and m["platform"] != prev["platform"]:
            sw.append({"utc": m["ts"], "from": prev["platform"], "to": m["platform"], "by": m["role"], "msg_id": m["id"]})
        prev = m
    out["platform_switches"] = sw
    rc = Counter(m["role"] for m in direct if m["type"] == "recall" or m["unsent"])
    for m in msgs:   # system recall notices (WeChat JSON): not a turn, but still tell who recalled
        if m["chat_kind"] == "direct" and m["role"] == "system" and m["unsent"]:
            rc[recall_by(m["text"])] += 1
    out["recalls"] = dict(rc)
    out["period"] = {"first_utc": direct[0]["ts"], "last_utc": direct[-1]["ts"],
                     "days": (direct[-1]["dt"] - direct[0]["dt"]).days + 1,
                     "by_platform": dict(Counter(m["platform"] for m in direct)),
                     "by_role": dict(Counter(m["role"] for m in direct))}
    # daily volume in the target's local calendar
    day = defaultdict(lambda: {"me": 0, "target": 0})
    for m in direct:
        day[tz["target"].local(m["dt"]).date().isoformat()][m["role"]] += 1
    out["daily_target_calendar"] = [{"date": d, **v} for d, v in sorted(day.items())]
    out["reply_events"] = [{k: v for k, v in r.items() if k != "i"} for r in replies]
    return out


def mentions(people, msgs):
    """Third-party chats: windows where the target is probably being talked about (alias match)."""
    names = [n for n in people["target"]["names"] + people["target"].get("aliases", []) if len(n) >= 1]
    strong = [n for n in people["target"]["names"]]
    rx_strong = re.compile("|".join(map(re.escape, strong)), re.I) if strong else None
    rx_alias = re.compile("|".join(map(re.escape, people["target"].get("aliases", []))), re.I) \
        if people["target"].get("aliases") else None
    third = [m for m in msgs if m["chat_kind"] == "third_party"]
    hits = []
    for m in third:
        t = m["text"] or ""
        if rx_strong and rx_strong.search(t):
            hits.append({"id": m["id"], "utc": m["ts"], "strength": "name"})
        elif rx_alias and rx_alias.search(t):
            hits.append({"id": m["id"], "utc": m["ts"], "strength": "alias_or_pronoun"})
    return {"third_party_msgs": len(third), "hits": len(hits),
            "by_strength": dict(Counter(h["strength"] for h in hits)), "hit_ids": [h["id"] for h in hits]}


def alias_mentions(people, msgs):
    """Third-party alias table (people.yaml `third_parties`): how many messages mention each person by any alias."""
    tp = people.get("third_parties") or {}
    if isinstance(tp, list):
        tp = {x["id"]: x for x in tp}
    out = {}
    for pid, p in tp.items():
        al = [a for a in (p.get("aliases") or p.get("names") or []) if a]
        if not al:
            continue
        rx = re.compile("|".join(map(re.escape, al)), re.I)
        hits = [m for m in msgs if m["role"] != "system" and rx.search(m["text"] or "")]
        out[pid] = {"label": p.get("label"), "aliases": al, "confirmed": bool(p.get("confirmed")),
                    "evidence": p.get("evidence"), "role": p.get("role"), "n_msgs": len(hits),
                    "by_chat_kind": dict(Counter(m["chat_kind"] for m in hits))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    people, msgs = load(a.db)
    res = compute(people, msgs)
    res["third_party"] = mentions(people, msgs)
    res["alias_mentions"] = alias_mentions(people, msgs)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    sys.exit(main())
