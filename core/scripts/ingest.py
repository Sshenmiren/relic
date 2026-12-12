#!/usr/bin/env python3
"""RELIC M0 — ingest chat exports into one SQLite store. No LLM.

Every person has their own IANA time zone; all timestamps are stored in UTC.

people.yaml
  me:     {names: [阿明, Ming, ming_ig], tz: America/Los_Angeles}
  target: {names: [小雨, Rain, rain.hk], tz: Asia/Hong_Kong, aliases: [她, 雨, 那个香港女生]}
  others:                       # optional: friends in third-party chats
    - {names: [老王], tz: America/Los_Angeles}

sources.yaml
  - {path: exports/wechat_rain.csv, platform: wechat, kind: direct}
  - {path: exports/instagram/inbox/rain_123/, platform: instagram, kind: direct}
  - {path: exports/wechat_laowang.txt, platform: wechat, kind: third_party, export_tz: America/Los_Angeles}
  # export_tz: the zone of the device that wrote textual timestamps (only used when no unix time exists)

Per-thread roles (threads.yaml, optional; or a `threads:` map inside a sources.yaml entry) — needed for Instagram
exports where every counterpart is shown as "Instagram 用户" and for WeChat/IG files holding many conversations:
  instagramyonghu_000000000000003: {role: target, evidence: "...", confidence: 0.6}   # target | other | spam | exclude
  role target  -> dyad (direct)      role other -> third-party chat (scanned for mentions of the target)
  role spam / exclude -> ingested but EXCLUDED from dyad metrics and listed in the report

Sources may be: WeChat CSV / TXT / HTML / JSON ({"messages":[...]}, tolerant of a missing leading "{"),
Instagram folder (one thread or an inbox of many), Instagram .zip (only message_*.json members are read; media members
are never opened, only counted).

Usage: python ingest.py --people people.yaml --sources sources.yaml --db relic.db [--threads threads.yaml]
"""
from __future__ import annotations

import argparse
import csv
import html
import io
import json
import os
import re
import sqlite3
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from zoneinfo import ZoneInfo

import yaml

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY,
  platform TEXT, chat_id TEXT, chat_kind TEXT,      -- direct | third_party | excluded (spam / user-excluded thread)
  ts_utc TEXT, ts_source TEXT,                       -- unix | text(<zone>)
  sender_name TEXT, sender_role TEXT,                -- me | target | other | system | unknown
  type TEXT, text TEXT, call_secs REAL, unsent INTEGER DEFAULT 0,
  reactions TEXT, src_ref TEXT, quote TEXT, occ INTEGER DEFAULT 0,
  UNIQUE(platform, chat_id, ts_utc, sender_name, text, occ)
);
CREATE INDEX IF NOT EXISTS ix_ts ON messages(ts_utc);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS sources (id INTEGER PRIMARY KEY, kind TEXT, path TEXT, owner TEXT, note TEXT,
  parsed INT, inserted INT);
CREATE TABLE IF NOT EXISTS threads (platform TEXT, chat_id TEXT, source TEXT, title TEXT, counterpart_raw TEXT,
  role TEXT, classified_by TEXT, chat_kind TEXT, evidence TEXT, confidence REAL, confirmed INT, handle TEXT,
  n_msgs INT, PRIMARY KEY(platform, chat_id));
CREATE TABLE IF NOT EXISTS problems (source TEXT, chat_id TEXT, code TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS alias (person_id TEXT, raw TEXT, kind TEXT, label TEXT, confirmed INT, evidence TEXT, role TEXT,
  PRIMARY KEY(person_id, raw));
CREATE TABLE IF NOT EXISTS narratives (id TEXT PRIMARY KEY, window_from TEXT, window_to TEXT, event TEXT, actors TEXT,
  source TEXT DEFAULT 'user_recollection', confidence REAL, known_at TEXT, audience TEXT, corroboration TEXT,
  note TEXT, raw TEXT);   -- what the user narrated and the export lacks; NOT chat messages
"""

TYPE_RX = [
    ("image", r"^\[(图片|照片|Photo|Image)\]$|^(sent|shared) a photo|^\[img\]"),
    ("voice", r"^\[(语音|Voice|Audio)\]|^voice message|audio omitted"),
    ("video", r"^\[(视频|Video)\]|video omitted"),
    ("sticker", r"^\[(动画表情|表情|Sticker|GIF)\]|sticker omitted"),
    ("call", r"通话时长|语音通话|视频通话|Call duration|Started a (video|audio) chat|(Video|Audio) chat ended|Missed (video|audio) call|已取消|对方已拒绝|未接通|missed call"),
    ("recall", r"撤回了一条消息|unsent a message"),
    ("system", r"^\[(系统消息|System)\]|拍了拍|以上是打招呼的内容|你已添加了|now connected"),
    ("link", r"https?://|^\[(链接|Link|文件|File)\]|shared a (link|post|reel|story)"),
]


def classify(text: str) -> str:
    t = (text or "").strip()
    for typ, rx in TYPE_RX:
        if re.search(rx, t, re.I):
            return typ
    return "text" if t else "empty"


def call_seconds(text: str):
    m = re.search(r"(?:通话时长|Call duration|Duration)[:：\s]*((\d{1,2}):)?(\d{1,2}):(\d{2})", text or "", re.I)
    if not m:
        return None
    h = int(m.group(2) or 0)
    return h * 3600 + int(m.group(3)) * 60 + int(m.group(4))


def utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ instagram
IG_PLACEHOLDERS = {"instagram 用户", "instagram user", "其他用户", "other user"}
MSG_JSON = re.compile(r"(^|/)message_\d+\.json$")
MAX_JSON_BYTES = 256 * 1024 * 1024


def fix_mojibake(s):
    """IG/Facebook JSON exports encode UTF-8 bytes as latin-1 code points ("æ\x88\x91" for "我")."""
    if not isinstance(s, str):
        return s
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def fix_all(o):
    """Mojibake fix on every string of a JSON structure (names, titles, content, reactions...)."""
    if isinstance(o, str):
        return fix_mojibake(o)
    if isinstance(o, list):
        return [fix_all(x) for x in o]
    if isinstance(o, dict):
        return {k: fix_all(v) for k, v in o.items()}
    return o


def is_placeholder(name):
    return (name or "").strip().lower() in IG_PLACEHOLDERS


def detect_owner(threads, me_names=()):
    """Owner of an IG export = the participant present in every thread, ignoring placeholder names
    ("Instagram 用户" ...). A name from people.yaml `me.names` wins. None if ambiguous."""
    sets = [{p.get("name") for p in d.get("participants", []) if isinstance(p, dict) and p.get("name")}
            for d in threads]
    sets = [{n for n in s if not is_placeholder(n)} for s in sets]
    mine = {n.lower() for n in me_names}
    counts = {}
    for s in sets:
        for n in s:
            counts[n] = counts.get(n, 0) + 1
    if not counts:
        return None
    hit = [n for n in counts if n.lower() in mine]
    if hit:
        return max(hit, key=counts.get)
    common = set.intersection(*sets) if sets else set()
    if len(common) == 1:
        return next(iter(common))
    top = max(counts.values())
    best = [n for n, c in counts.items() if c == top]
    return best[0] if len(best) == 1 else None


def _collect_ig(path: Path):
    """-> ([(thread_id, file_label, raw_dict)], n_skipped_non_message_files). Never opens media."""
    items, skipped = [], 0
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for zi in sorted(z.infolist(), key=lambda i: i.filename):
                n = zi.filename
                if n.endswith("/"):
                    continue
                if not MSG_JSON.search(n):
                    skipped += 1           # photos / videos / html ... : counted, never read
                    continue
                if zi.file_size > MAX_JSON_BYTES:
                    raise ValueError(f"{path}:{n} is suspiciously large")
                tid = PurePosixPath(n).parent.name or Path(path).stem
                items.append((tid, n, json.loads(z.read(zi).decode("utf-8"))))
    elif path.is_dir():
        for f in sorted(path.rglob("message_*.json")):
            items.append((f.parent.name, f.name, json.loads(f.read_text(encoding="utf-8"))))
        skipped = sum(1 for _r, _d, fs in os.walk(path) for x in fs if not re.fullmatch(r"message_\d+\.json", x))
    else:
        items.append((path.parent.name or path.stem, path.name, json.loads(path.read_text(encoding="utf-8"))))
    if not items:
        raise ValueError(f"{path}: no message_*.json")
    return items, skipped


def parse_instagram(path: Path, me_names=(), info=None):
    """Folder with one thread, inbox folder with many thread folders, a .zip of either, or one message_N.json.
    chat id = thread folder name (stable; titles are often the placeholder). Every string is mojibake-fixed."""
    info = info if info is not None else {}
    items, skipped = _collect_ig(Path(path))
    items = [(tid, label, fix_all(d)) for tid, label, d in items]
    owner = detect_owner([d for _t, _l, d in items], me_names)
    info.update(owner=owner, skipped_media=skipped, format="instagram", problems=info.get("problems", []),
                threads=info.get("threads", {}))
    if owner is None:
        info["problems"].append((None, "ig_owner_unknown", "could not detect the export owner; rely on me.names"))
    out = []
    for tid, label, data in items:
        cp = [p.get("name") for p in data.get("participants", []) if p.get("name") and p.get("name") != owner]
        t = info["threads"].setdefault(tid, {"platform": "instagram", "title": data.get("title") or "", "cp": set()})
        t["cp"].update(cp)
        for m in data.get("messages", []):
            if "timestamp_ms" not in m:
                info["problems"].append((tid, "ig_message_without_timestamp", label))
                continue
            text = m.get("content") or ""
            typ = None
            if not text:
                if m.get("photos"):
                    text, typ = "[图片]", "image"
                elif m.get("videos"):
                    text, typ = "[视频]", "video"
                elif m.get("audio_files"):
                    text, typ = "[语音]", "voice"
                elif m.get("share"):
                    text, typ = "[分享] " + ((m["share"] or {}).get("link") or ""), "link"
                elif m.get("sticker"):
                    text, typ = "[表情]", "sticker"
            reacts = [{"by": r.get("actor"), "r": r.get("reaction")} for r in m.get("reactions") or []]
            secs = m.get("call_duration")
            out.append({"ts": datetime.fromtimestamp(m["timestamp_ms"] / 1000, timezone.utc), "ts_source": "unix",
                        "name": m.get("sender_name"), "is_owner": bool(owner and m.get("sender_name") == owner),
                        "text": text, "type": typ, "call_secs": float(secs) if secs is not None else None,
                        "unsent": int(bool(m.get("is_unsent"))), "reactions": reacts or None, "chat": tid,
                        "src_ref": f"{tid}/{label}#{m['timestamp_ms']}"})
    return out


# ------------------------------------------------------------------ wechat JSON ({"messages":[...]})
WX_TYPE = {"image": "image", "video": "video", "voice": "voice", "emoji": "sticker", "voip": "call",
           "link": "link", "chatHistory": "link", "file": "link", "transfer": "transfer", "redPacket": "transfer",
           "system": "system"}
RECALL_RX = re.compile(r"撤回了一条消息|recalled a message|unsent a message", re.I)


def load_wechat_json_text(raw):
    """-> (dict, problems). Repairs a missing leading '{' (some exporters start at `"messages": [`)."""
    probs = []
    s = raw.lstrip("﻿")
    try:
        d = json.loads(s)
    except json.JSONDecodeError:
        if s.lstrip().startswith('"messages"'):
            probs.append(("wx_missing_open_brace", 'file starts with "messages": and has no outer {; repaired'))
            d = json.loads("{" + s)
        else:
            raise
    if isinstance(d, list):
        d = {"messages": d}
    return d, probs


def sniff_wechat_json(head: str):
    return '"messages"' in head and ("createTime" in head or "senderUsername" in head)


def recall_by(text):
    """System recall notice -> who recalled: '你撤回了…' / 'You recalled…' is the user, otherwise the counterpart."""
    t = (text or "").strip()
    return "me" if t.startswith("你") or t.lower().startswith("you ") else "target"


def parse_wechat_json(path: Path, info=None):
    info = info if info is not None else {}
    d, probs = load_wechat_json_text(path.read_text(encoding="utf-8-sig"))
    info.update(format="wechat_json", problems=info.get("problems", []) + [(None, c, t) for c, t in probs],
                threads=info.get("threads", {}), wx_duplicates=0, system_messages=0)
    msgs = d.get("messages", [])
    info["owner"] = next((m.get("senderUsername") for m in msgs if m.get("isSent")), None)
    seen, occ, out = set(), {}, []
    for i, m in enumerate(msgs):
        if "createTime" not in m:
            info["problems"].append((None, "wx_message_without_time", str(m.get("id"))))
            continue
        sid = m.get("serverId")
        key = (sid, m["createTime"], m.get("content")) if sid else ("id", m.get("id"), i)
        if key in seen:
            info["wx_duplicates"] += 1
            info["problems"].append((m.get("conversationUsername"), "wx_duplicate",
                                     f"serverId {sid} at {m.get('createTimeText')}"))
            continue
        seen.add(key)
        conv = m.get("conversationUsername") or path.stem
        rt = m.get("renderType") or "text"
        text = (m.get("title") or m.get("amount") or "") if rt in ("transfer", "redPacket") else \
            (m.get("content") or m.get("title") or "")
        name = m.get("senderDisplayName") or m.get("senderUsername") or ""
        t = info["threads"].setdefault(conv, {"platform": "wechat", "title": conv, "cp": set()})
        if not m.get("isSent") and rt != "system":
            t["cp"].add(name)
        typ = WX_TYPE.get(rt)
        row = {"ts": datetime.fromtimestamp(m["createTime"], timezone.utc), "ts_source": "unix", "name": name,
               "username": m.get("senderUsername"), "text": text, "type": typ, "chat": conv,
               "call_secs": call_seconds(text) if rt == "voip" else None, "unsent": 0,
               "quote": m.get("quoteContent") or None, "assume_counterpart": not m.get("isGroup"),
               "src_ref": f"{path.name}#{m.get('id') or i}"}
        if rt == "system":   # recall notices, "以上是打招呼的消息", transfer expiry...: never anyone's speech
            row.update(role="system", type="system", unsent=int(bool(RECALL_RX.search(text))))
            info["system_messages"] += 1
        elif m.get("isSent"):
            row["role"] = "me"
        k = (conv, m["createTime"], name, text)
        row["occ"] = occ.get(k, 0)      # same-second repeat with another serverId is a real repeat, not a duplicate
        occ[k] = row["occ"] + 1
        out.append(row)
    return out


# ------------------------------------------------------------------ wechat csv (MemoTrace / 留痕 style)
CSV_ALIASES = {
    "is_sender": ["IsSender", "is_sender", "isSend", "is_send", "发送者是自己"],
    "unix": ["CreateTime", "create_time", "createTime", "timestamp"],
    "strtime": ["StrTime", "str_time", "time", "时间", "Time"],
    "text": ["StrContent", "str_content", "content", "msg", "内容", "message", "Content"],
    "type": ["Type", "type", "类型", "msg_type"],
    "sender": ["Sender", "sender", "NickName", "nickname", "发送人", "talker_name", "Remark"],
}


def _col(header, key):
    for a in CSV_ALIASES[key]:
        if a in header:
            return a
    return None


def parse_wechat_csv(path: Path, export_tz: str, me_names, other_name=None):
    rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig"))))
    if not rows:
        return []
    h = rows[0].keys()
    c = {k: _col(h, k) for k in CSV_ALIASES}
    if not c["text"] or not (c["unix"] or c["strtime"]):
        raise ValueError(f"{path}: cannot find content/time columns in {list(h)}")
    out = []
    for i, r in enumerate(rows):
        if c["unix"] and str(r.get(c["unix"]) or "").strip().isdigit():
            v = int(r[c["unix"]])
            ts, src = datetime.fromtimestamp(v / 1000 if v > 10 ** 11 else v, timezone.utc), "unix"
        else:
            ts, src = _parse_text_dt(r[c["strtime"]], export_tz), f"text({export_tz})"
        name = (r.get(c["sender"]) or "").strip() if c["sender"] else ""
        if c["is_sender"] and str(r.get(c["is_sender"])).strip() in ("1", "True", "true", "是"):
            name = me_names[0]
        elif c["is_sender"] and not name and other_name:
            name = other_name  # direct chat: not me → the other person
        text = r.get(c["text"]) or ""
        wtype = str(r.get(c["type"]) or "") if c["type"] else ""
        typ = {"3": "image", "34": "voice", "43": "video", "47": "sticker", "50": "call", "10000": "system"}.get(wtype)
        out.append({"ts": ts, "ts_source": src, "name": name, "text": text, "type": typ,
                    "call_secs": call_seconds(text), "chat": path.stem, "src_ref": f"{path.name}#{i}"})
    return out


# ------------------------------------------------------------------ wechat txt / html / plain
_DT = r"(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}[ T]\d{1,2}:\d{2}(?::\d{2})?)"
HDR = [re.compile(rf"^{_DT}\s+(.{{1,30}}?)[:：]\s?(.+)$"),   # ts name: text
       re.compile(rf"^{_DT}\s+(.{{1,30}}?)\s*$"),             # ts name   (text on next lines)
       re.compile(rf"^(.{{1,30}}?)\s+{_DT}\s*$")]             # name ts


def _parse_text_dt(s, tz):
    s = s.strip().replace("/", "-").replace(".", "-").replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=ZoneInfo(tz))
        except ValueError:
            pass
    raise ValueError(f"bad datetime {s!r}")


def parse_wechat_text(path: Path, export_tz: str):
    raw = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in (".html", ".htm"):
        raw = re.sub(r"(?is)<(script|style).*?</\1>", "", raw)
        raw = re.sub(r"(?i)<br\s*/?>|</(p|div|li|tr|span|td)>", "\n", raw)
        raw = html.unescape(re.sub(r"<[^>]+>", "", raw))
    out, cur = [], None
    for line in (l.strip() for l in raw.splitlines()):
        if not line:
            continue
        m0, m1, m2 = (r.match(line) for r in HDR)
        if m0 or m1 or m2:
            if cur:
                out.append(cur)
            if m0:
                cur = {"ts": _parse_text_dt(m0.group(1), export_tz), "name": m0.group(2).strip(), "lines": [m0.group(3)]}
            elif m1:
                cur = {"ts": _parse_text_dt(m1.group(1), export_tz), "name": m1.group(2).strip(), "lines": []}
            else:
                cur = {"ts": _parse_text_dt(m2.group(2), export_tz), "name": m2.group(1).strip(), "lines": []}
        elif cur is not None:
            cur["lines"].append(line)
    if cur:
        out.append(cur)
    return [{"ts": m["ts"], "ts_source": f"text({export_tz})", "name": m["name"], "text": "\n".join(m["lines"]),
             "type": None, "call_secs": call_seconds("\n".join(m["lines"])), "chat": path.stem,
             "src_ref": f"{path.name}#{i}"} for i, m in enumerate(out)]


# ------------------------------------------------------------------ roles & store
THREAD_ROLES = {"target": "target", "dyad": "target", "other": "other", "spam": "spam", "exclude": "exclude",
                "excluded": "exclude", "ambiguous": "exclude", "unclear": "exclude"}
ROLE_KIND = {"target": "direct", "other": "third_party", "spam": "excluded", "exclude": "excluded"}


def role_of(name, people):
    n = (name or "").strip().lower()
    for role in ("me", "target"):
        if n in {x.lower() for x in people[role]["names"]}:
            return role
    for o in people.get("others") or []:
        if n in {x.lower() for x in o["names"]}:
            return "other"
    return "unknown"


def thread_key(k):
    return re.sub(r"^(ig|wx|instagram|wechat):", "", str(k).strip())


def norm_threads(threads):
    """threads.yaml -> {thread_id: {role, evidence, confidence, confirmed, handle}} (role normalised)."""
    out = {}
    for k, v in (threads or {}).items():
        v = {"role": v} if isinstance(v, str) else dict(v or {})
        role = THREAD_ROLES.get(str(v.get("role") or v.get("status") or "").strip().lower())
        if role is None:
            raise ValueError(f"threads: {k}: role must be target | other | spam | exclude (got {v.get('role')!r})")
        v["role"] = role
        v.setdefault("evidence", v.get("who_is_X"))
        out[thread_key(k)] = v
    return out


def load_source(src, people, base, info):
    p = (base / src["path"]).resolve()
    plat = src.get("platform", "wechat")
    tz = src.get("export_tz") or people["me"]["tz"]
    if plat == "instagram":
        return parse_instagram(p, people["me"]["names"], info)
    if p.suffix.lower() == ".json":
        return parse_wechat_json(p, info)
    info.setdefault("format", p.suffix.lower().lstrip(".") or "text")
    if p.suffix.lower() == ".csv":
        rows = parse_wechat_csv(p, tz, people["me"]["names"],
                                people["target"]["names"][0] if src.get("kind", "direct") == "direct" else None)
    else:
        rows = parse_wechat_text(p, tz)
    for r in rows:
        info.setdefault("threads", {}).setdefault(r["chat"], {"platform": plat, "title": r["chat"], "cp": set()})
    return rows


def load_narratives(path):
    """narratives.yaml / .json: list (or {narratives: [...]}) of events the user narrated that the export lacks."""
    raw = Path(path).read_text(encoding="utf-8")
    d = json.loads(raw) if str(path).endswith(".json") else yaml.safe_load(raw)
    return (d.get("narratives") if isinstance(d, dict) else d) or []


def store_narratives(con, narratives):
    for n in narratives or []:
        for req in ("id", "window_from", "window_to", "event"):
            if not n.get(req):
                raise ValueError(f"narrative missing {req}: {n}")
        actors = n.get("actors") or []
        con.execute("INSERT OR REPLACE INTO narratives VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (str(n["id"]), str(n["window_from"]), str(n["window_to"]), n["event"],
                     ",".join(actors) if isinstance(actors, list) else str(actors),
                     n.get("source") or "user_recollection", n.get("confidence"),
                     str(n["known_at"]) if n.get("known_at") else None, n.get("audience"),
                     n.get("corroboration"), n.get("note"), json.dumps(n, ensure_ascii=False, default=str)))


def store_aliases(con, people):
    """alias table: who is who. me/target names (+ how others refer to them) and the third-party alias table."""
    def put(pid, raw, kind, label=None, confirmed=1, evidence=None, role=None):
        con.execute("INSERT OR REPLACE INTO alias VALUES(?,?,?,?,?,?,?)", (pid, str(raw), kind, label, int(bool(confirmed)),
                                                                           evidence, role))
    for pid in ("me", "target"):
        for n in people[pid].get("names") or []:
            put(pid, n, "account_name")
        for n in people[pid].get("aliases") or []:
            put(pid, n, "alias", confirmed=0, evidence="people.yaml aliases (pronouns hit at low confidence)"
                if pid == "target" else None)
    for i, o in enumerate(people.get("others") or []):
        for n in o["names"]:
            put(f"other{i + 1}", n, "account_name")
    tp = people.get("third_parties") or {}
    if isinstance(tp, list):
        tp = {x["id"]: x for x in tp}
    for pid, p in tp.items():
        for a in p.get("aliases") or p.get("names") or []:
            put(pid, a, "alias", p.get("label"), p.get("confirmed", 0), p.get("evidence"), p.get("role"))


def ingest(people, sources, db_path, base=Path("."), threads=None, narratives=None, exclusions=None):
    for role in ("me", "target"):
        ZoneInfo(people[role]["tz"])  # validate early
        for per in people[role].get("tz_periods") or []:
            ZoneInfo(per["tz"])
    cfg = norm_threads(threads)
    for src in sources:
        cfg.update(norm_threads(src.get("threads")))
    me_set = {x.lower() for x in people["me"]["names"]}
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    report, seen_threads, matched = [], {}, set()
    for src in sources:
        info = {"problems": [], "threads": {}}
        rows = load_source(src, people, base, info)
        kind = src.get("kind", "direct")
        plat = src.get("platform", "wechat")
        n_new = unknown = 0
        owner = info.get("owner")
        if owner and owner.lower() not in me_set and src.get("platform") != "wechat":
            info["problems"].append((None, "owner_not_in_people",
                                     f"detected owner {owner!r} is not in me.names; treated as you — add it to people.yaml"))
        for r in rows:
            chat = src.get("chat_id") or r.get("chat")
            tcfg = cfg.get(thread_key(chat))
            if tcfg:
                matched.add(thread_key(chat))
            trole = tcfg["role"] if tcfg else None
            names = {(r.get("name") or "").strip().lower(), (r.get("username") or "").strip().lower()}
            role = r.get("role")
            if role is None and (r.get("is_owner") or names & me_set):
                role = "me"
            if role is None:
                if trole == "target":
                    role = "target"
                elif trole:
                    role = "other"
                else:
                    role = role_of(r.get("name"), people)
                    if role == "unknown" and r.get("username"):
                        role = role_of(r["username"], people)
                    if role == "unknown" and r.get("assume_counterpart") and kind == "direct":
                        role = "target"   # direct 1:1 chat, not me -> the other person (as the CSV path does)
            row_kind = ROLE_KIND.get(trole, kind)
            if role == "unknown" and row_kind == "direct":
                unknown += 1
            text = r["text"] or ""
            cur = con.execute(
                "INSERT OR IGNORE INTO messages(platform,chat_id,chat_kind,ts_utc,ts_source,sender_name,sender_role,"
                "type,text,call_secs,unsent,reactions,src_ref,quote,occ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (plat, chat, row_kind, utc_iso(r["ts"]),
                 r["ts_source"], r["name"], role, r.get("type") or classify(text), text, r.get("call_secs"),
                 r.get("unsent", 0), json.dumps(r["reactions"], ensure_ascii=False) if r.get("reactions") else None,
                 r["src_ref"], r.get("quote"), r.get("occ", 0)))
            n_new += cur.rowcount
        for cid, t in info["threads"].items():
            cid = src.get("chat_id") or cid
            e = seen_threads.setdefault((plat, cid), {"title": t.get("title"), "cp": set(), "source": src["path"],
                                                      "kind": kind})
            e["cp"] |= t.get("cp", set())
        for chat, code, detail in info["problems"]:
            con.execute("INSERT INTO problems VALUES(?,?,?,?)", (src["path"], chat, code, detail))
        con.execute("INSERT INTO sources(kind,path,owner,note,parsed,inserted) VALUES(?,?,?,?,?,?)",
                    (info.get("format"), src["path"], owner,
                     f"{info.get('skipped_media', 0)} non-message files skipped unopened" if info.get("skipped_media")
                     else None, len(rows), n_new))
        report.append({"path": src["path"], "format": info.get("format"), "owner": owner, "parsed": len(rows),
                       "inserted": n_new, "duplicates": len(rows) - n_new, "unknown_senders_in_direct": unknown,
                       "skipped_media": info.get("skipped_media", 0), "wx_duplicates": info.get("wx_duplicates", 0),
                       "system_messages": info.get("system_messages", 0),
                       "problems": [{"code": c, "detail": d} for _ch, c, d in info["problems"]
                                    if c not in ("wx_duplicate",)]})
    for k in sorted(set(cfg) - matched):
        con.execute("INSERT INTO problems VALUES(?,?,?,?)", ("threads.yaml", k, "thread_cfg_unmatched",
                                                             "no thread with this id was ingested"))
    for (plat, cid), e in seen_threads.items():
        tcfg = cfg.get(thread_key(cid))
        by = dict(con.execute("SELECT sender_role,count(*) FROM messages WHERE platform=? AND chat_id=? GROUP BY 1",
                              (plat, cid)).fetchall())
        n = sum(by.values())
        if tcfg:
            role, how = tcfg["role"], "threads.yaml"
        elif by.get("target"):
            role, how = "target", "names"
        elif by.get("other"):
            role, how = "other", "names"
        else:
            role, how = "unclassified", "none"
        con.execute("INSERT OR REPLACE INTO threads VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (plat, cid, e["source"], e["title"], "|".join(sorted(e["cp"])), role, how,
                     ROLE_KIND.get(role, e["kind"]), (tcfg or {}).get("evidence"), (tcfg or {}).get("confidence"),
                     int(bool((tcfg or {}).get("confirmed"))), (tcfg or {}).get("handle"), n))
    apply_exclusions(con, exclusions)
    store_aliases(con, people)
    store_narratives(con, narratives)
    con.execute("INSERT OR REPLACE INTO meta VALUES('people', ?)", (json.dumps(people, ensure_ascii=False, default=str),))
    con.commit()
    con.close()
    return report


def apply_exclusions(con, exclusions):
    """excluded_messages.yaml: user-confirmed contamination inside an otherwise valid thread.
    Each rule: {chat_id, from, to (ISO UTC, inclusive), contains (optional substring), reason}. Matching messages get
    chat_kind='excluded' (kept for audit, dropped from dyad metrics) and are logged in problems. Keyed by content,
    not by messages.id, so a re-ingest that renumbers ids still hits the same rows."""
    for r in (exclusions or {}).get("exclusions", exclusions or []) if isinstance(exclusions, dict) else (exclusions or []):
        q = "UPDATE messages SET chat_kind='excluded' WHERE chat_id=? AND ts_utc>=? AND ts_utc<=?"
        args = [r["chat_id"], r["from"], r["to"]]
        if r.get("contains"):
            q += " AND text LIKE ?"; args.append(f"%{r['contains']}%")
        n = con.execute(q, args).rowcount
        con.execute("INSERT INTO problems VALUES(?,?,?,?)", ("excluded_messages.yaml", r["chat_id"], "user_excluded",
                                                             f"{n} msgs {r['from']}..{r['to']}: {r.get('reason', '')}"))


def _read_yaml_or_json(path):
    raw = Path(path).read_text(encoding="utf-8")
    return json.loads(raw) if str(path).endswith(".json") else yaml.safe_load(raw)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--people", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--threads")
    ap.add_argument("--narratives")
    a = ap.parse_args(argv)
    people = _read_yaml_or_json(a.people)
    sources = _read_yaml_or_json(a.sources)
    threads = _read_yaml_or_json(a.threads) if a.threads else None
    narr = load_narratives(a.narratives) if a.narratives else None
    for r in ingest(people, sources, a.db, Path(a.sources).resolve().parent, threads, narr):
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
