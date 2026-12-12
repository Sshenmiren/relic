"""M0 tests on a synthetic LA ↔ Hong Kong chat spanning the 2026-11-01 DST change."""
import json
import random
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from ingest import fix_mojibake, ingest  # noqa: E402
from timeline import compute, load, mentions  # noqa: E402

LA, HK = ZoneInfo("America/Los_Angeles"), ZoneInfo("Asia/Hong_Kong")
PEOPLE = {"me": {"names": ["Ming", "阿明"], "tz": "America/Los_Angeles"},
          "target": {"names": ["Rain", "小雨"], "tz": "Asia/Hong_Kong", "aliases": ["她"]},
          "others": [{"names": ["老王"], "tz": "America/Los_Angeles"}]}
AWAKE = {"me": (8, 24), "target": (10, 25)}  # local hours; 25 = 01:00 next day
TZ = {"me": LA, "target": HK}


def is_awake(role, dt):
    h = dt.astimezone(TZ[role]).hour
    a, b = AWAKE[role]
    return a <= h < b or (b > 24 and h < b - 24)


def next_wake(role, dt):
    t = dt
    while not is_awake(role, t):
        t += timedelta(minutes=10)
    return t


def gen():
    rng = random.Random(5)
    msgs = []  # (utc_dt, role, text)
    start = datetime(2026, 10, 1, tzinfo=timezone.utc)
    zh = ["今天好累", "哈哈哈真的", "你在干嘛", "刚下课", "吃了吗", "这个好好笑", "我也是", "明天要早起", "嗯嗯", "好呀"]
    quiet = [datetime(2026, 10, 20, tzinfo=HK), datetime(2026, 10, 22, tzinfo=HK), datetime(2026, 11, 9, tzinfo=HK),
             datetime(2026, 11, 12, tzinfo=HK)]
    for d in range(60):
        for _ in range(3):
            who = rng.choice(["me", "target"])
            t = start + timedelta(days=d, hours=rng.uniform(0, 24))
            if quiet[0] <= t <= quiet[1] or quiet[2] <= t <= quiet[3]:
                continue  # keep the planted events free of background chatter
            t = next_wake(who, t)
            for k in range(rng.randint(6, 12)):
                msgs.append((t, who, rng.choice(zh) + ("？" if rng.random() < .3 else "")))
                other = "target" if who == "me" else "me"
                lat = timedelta(minutes=rng.expovariate(1 / 4) + .5)
                t2 = t + lat
                if not is_awake(other, t2):
                    t2 = next_wake(other, t2) + timedelta(minutes=rng.uniform(5, 40))
                t, who = t2, other
    # --- planted events (HK afternoon = her awake) ---
    q = datetime(2026, 10, 21, 15, 0, tzinfo=HK)
    msgs.append((q, "me", "PLANT_A 你周末有空打个视频吗？"))
    msgs.append((q + timedelta(hours=9), "target", "PLANT_A_REPLY 抱歉刚看到"))
    # her sleep: he writes at HK 03:00, she answers at 10:20 → NOT a silence
    s = datetime(2026, 10, 25, 3, 0, tzinfo=HK)
    msgs.append((s, "me", "PLANT_B 刚看到一个很好笑的视频"))
    msgs.append((s + timedelta(hours=7, minutes=20), "target", "PLANT_B_REPLY 哈哈哈早"))
    # he texts three times, she replies next day afternoon → ONE silence, he texted again twice
    r = datetime(2026, 11, 10, 14, 0, tzinfo=HK)
    msgs += [(r, "me", "PLANT_C 在吗？"), (r + timedelta(hours=5), "me", "PLANT_C2 还好吗"),
             (r + timedelta(hours=9), "me", "PLANT_C3 ？"), (r + timedelta(hours=24), "target", "PLANT_C_REPLY 在")]
    # goodnight left unanswered → not a silence
    g = datetime(2026, 11, 15, 16, 0, tzinfo=HK)
    msgs += [(g, "target", "PLANT_D 晚安啦"), (g + timedelta(hours=14), "me", "PLANT_D_NEXT 早")]
    msgs.sort(key=lambda x: x[0])
    # de-collide: planted messages must not be merged with neighbouring generated ones
    return msgs


def write_ig(path, msgs):
    data = {"participants": [{"name": "Rain"}, {"name": "Ming"}], "title": "Rain", "messages": []}
    for dt, role, text in reversed(msgs):  # IG stores newest first
        moj = text.encode("utf-8").decode("latin-1")
        data["messages"].append({"sender_name": "Ming" if role == "me" else "Rain",
                                 "timestamp_ms": int(dt.timestamp() * 1000), "content": moj})
    path.mkdir(parents=True, exist_ok=True)
    (path / "message_1.json").write_text(json.dumps(data), encoding="utf-8")


def write_csv(path, msgs):
    lines = ["localId,Type,IsSender,CreateTime,StrContent,StrTime"]
    for i, (dt, role, text) in enumerate(msgs):
        st = dt.astimezone(LA).strftime("%Y-%m-%d %H:%M:%S")
        lines.append(f'{i},1,{1 if role == "me" else 0},{int(dt.timestamp())},"{text}",{st}')
    path.write_text("\n".join(lines), encoding="utf-8")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("relic")
    msgs = gen()
    cut = len(msgs) // 2
    write_csv(d / "wechat.csv", msgs[:cut + 5])          # 5 overlapping msgs → dedup across platforms? (different platform: kept)
    write_ig(d / "ig", msgs[cut:])
    (d / "laowang.txt").write_text("2026-11-20 10:00:00 老王\n你跟Rain怎么样了\n\n2026-11-20 10:01:00 阿明\n她最近好像很忙\n",
                                   encoding="utf-8")
    sources = [{"path": "wechat.csv", "platform": "wechat", "kind": "direct"},
               {"path": "ig", "platform": "instagram", "kind": "direct"},
               {"path": "laowang.txt", "platform": "wechat", "kind": "third_party", "export_tz": "America/Los_Angeles"}]
    rep = ingest(PEOPLE, sources, d / "relic.db", d)
    people, rows = load(d / "relic.db")
    return d, rep, people, rows, compute(people, rows), msgs


def test_ingest_counts_and_mojibake(built):
    d, rep, people, rows, T, msgs = built
    assert rep[0]["unknown_senders_in_direct"] == 0 and rep[1]["unknown_senders_in_direct"] == 0
    assert fix_mojibake("我".encode("utf-8").decode("latin-1")) == "我"
    texts = {r["text"] for r in rows if r["platform"] == "instagram"}
    assert any("哈" in t or "你" in t for t in texts)  # decoded, not "å"-garbage
    con = sqlite3.connect(d / "relic.db")
    assert con.execute("SELECT count(*) FROM messages WHERE chat_kind='direct'").fetchone()[0] >= len(msgs)


def test_dst_gap_seen(built):
    T = built[4]
    assert T["tz_gap_hours_seen"] == [15.0, 16.0]


def test_sleep_inferred_not_assumed(built):
    T = built[4]
    hk_sleep = set(T["awake"]["target"]["sleep_hours"])
    assert {3, 4, 5, 6, 7} <= hk_sleep and 15 not in hk_sleep
    la_sleep = set(T["awake"]["me"]["sleep_hours"])
    assert {2, 3, 4, 5} <= la_sleep and 15 not in la_sleep


def _ev(T, msg_text_prefix, rows):
    ids = {r["id"] for r in rows if (r["text"] or "").startswith(msg_text_prefix)}
    return [s for s in T["silences"] if set(s["msg_ids"]) & ids]


def test_planted_silence_detected(built):
    d, rep, people, rows, T, msgs = built
    ev = _ev(T, "PLANT_A ", rows)
    assert len(ev) == 1 and ev[0]["silent"] == "target" and ev[0]["ended_by"] == "reply"
    assert ev[0]["awake_hours"] > 5


def test_night_is_not_silence(built):
    d, rep, people, rows, T, msgs = built
    assert _ev(T, "PLANT_B ", rows) == []


def test_run_is_one_silence(built):
    d, rep, people, rows, T, msgs = built
    ev = _ev(T, "PLANT_C ", rows)
    assert len(ev) == 1 and ev[0]["waiting_side_texted_again"] == 2
    assert ev[0]["waiting_side_gave_in_after_hours"] is not None
    assert _ev(T, "PLANT_C2", rows) == [] and _ev(T, "PLANT_C3", rows) == []


def test_goodnight_not_silence(built):
    d, rep, people, rows, T, msgs = built
    assert _ev(T, "PLANT_D ", rows) == []


def test_third_party_mentions(built):
    d, rep, people, rows, T, msgs = built
    M = mentions(people, rows)
    assert M["third_party_msgs"] == 2 and M["by_strength"] == {"name": 1, "alias_or_pronoun": 1}


def test_latency_is_awake_time(built):
    T = built[4]
    lt = T["latency"]["target"]
    assert lt["median_awake_min"] < 15 and lt["n"] > 100


# =====================================================================================================
# Ported from the real-format rebuild: WeChat JSON, IG zip / inbox, per-thread roles, tz_periods,
# monthly sleep, coverage gaps, narratives, alias table
# =====================================================================================================
import zipfile  # noqa: E402

import ingest as I  # noqa: E402
import timeline as TL  # noqa: E402

MOJI_PLACEHOLDER = "Instagram 用户".encode("utf-8").decode("latin-1")


def _ts(s, tz):
    """local wall time in `tz` -> aware UTC datetime (so subtraction is real elapsed time, DST included)"""
    return datetime.fromisoformat(s).replace(tzinfo=ZoneInfo(tz)).astimezone(timezone.utc)


def _flat_prof(block):
    """awake-profile dict as awake_seconds expects: weight 1 awake, ~0 asleep, `block` = sleep hours."""
    return {"weights": [0.02 if h in block else 1.0 for h in range(24)], "sleep_block": block,
            "wake_hour": (block[-1] + 1) % 24}


def test_mojibake_ig_string():
    assert I.fix_mojibake(MOJI_PLACEHOLDER) == "Instagram 用户"
    assert I.fix_mojibake("已经正常") == "已经正常" and I.fix_mojibake("café") == "café"
    assert I.fix_all({"a": [MOJI_PLACEHOLDER, {"b": MOJI_PLACEHOLDER}]}) == {"a": ["Instagram 用户", {"b": "Instagram 用户"}]}


def test_wechat_missing_brace():
    d, probs = I.load_wechat_json_text('\n  "messages": [\n {"a":1}\n ]\n}\n')
    assert d["messages"] == [{"a": 1}] and probs[0][0] == "wx_missing_open_brace"
    d, probs = I.load_wechat_json_text('{"messages": []}')
    assert probs == []


def test_ig_owner_ignores_placeholder():
    th = [{"participants": [{"name": "Instagram 用户"}, {"name": "阿明"}]}] * 2
    assert I.detect_owner(th) == "阿明"
    th = [{"participants": [{"name": n}, {"name": "阿明"}]} for n in ("Other user", "其他用户", "Instagram User")]
    assert I.detect_owner(th) == "阿明"
    # people.yaml names win when both sides are real names
    assert I.detect_owner([{"participants": [{"name": "a"}, {"name": "b"}]}], me_names=["b"]) == "b"
    assert I.detect_owner([{"participants": [{"name": "a"}, {"name": "b"}]}]) is None


def _ig_thread(msgs, other=MOJI_PLACEHOLDER, owner="ming_ig"):
    return {"participants": [{"name": other}, {"name": owner}], "title": other,
            "messages": [{"sender_name": s, "timestamp_ms": t, "content": c} for s, t, c in msgs]}


IG_PEOPLE = {"me": {"names": ["ming_ig", "阿明"], "tz": "America/Los_Angeles"},
             "target": {"names": ["小猫"], "tz": "Asia/Hong_Kong"}}


def test_ig_zip_skips_media_and_roles(tmp_path):
    zp = tmp_path / "ig.zip"
    t1 = _ig_thread([("ming_ig", 1000, "hi"), (MOJI_PLACEHOLDER, 2000, "你好".encode().decode("latin-1"))])
    t2 = _ig_thread([("ming_ig", 3000, "buy"), (MOJI_PLACEHOLDER, 4000, "promo")])
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("inbox/her_1/message_1.json", json.dumps(t1))
        z.writestr("inbox/spam_2/message_1.json", json.dumps(t2))
        z.writestr("inbox/her_1/photos/1.jpg", b"\xff\xd8 not a real image")
        z.writestr("inbox/her_1/videos/1.mp4", b"\x00\x00")
    threads = {"her_1": {"role": "target", "evidence": "x", "confidence": 0.9},
               "ig:spam_2": {"role": "spam", "evidence": "bot", "confidence": 0.95}}
    rep = ingest(IG_PEOPLE, [{"path": str(zp), "platform": "instagram", "kind": "direct"}], tmp_path / "x.db", tmp_path, threads)
    assert rep[0]["skipped_media"] == 2 and rep[0]["owner"] == "ming_ig" and rep[0]["unknown_senders_in_direct"] == 0
    con = sqlite3.connect(tmp_path / "x.db")
    rows = con.execute("SELECT chat_id,chat_kind,sender_role,text FROM messages ORDER BY ts_utc").fetchall()
    assert rows == [("her_1", "direct", "me", "hi"), ("her_1", "direct", "target", "你好"),
                    ("spam_2", "excluded", "me", "buy"), ("spam_2", "excluded", "other", "promo")]
    assert con.execute("SELECT role FROM threads WHERE chat_id='spam_2'").fetchone()[0] == "spam"
    # the dyad engine never sees the excluded thread
    people, msgs = load(tmp_path / "x.db")
    assert compute(people, msgs)["n_direct_msgs"] == 2 and compute(people, msgs)["n_excluded_thread_msgs"] == 2


def test_ig_inbox_dir_many_threads_and_unclassified(tmp_path):
    inbox = tmp_path / "inbox"
    for name, other in (("a_1", MOJI_PLACEHOLDER), ("b_2", MOJI_PLACEHOLDER), ("c_3", "小猫")):
        (inbox / name).mkdir(parents=True)
        (inbox / name / "message_1.json").write_text(json.dumps(_ig_thread([("阿明", 1000, "x"), (other, 2000, "y")],
                                                                          other=other, owner="阿明")), encoding="utf-8")
    thr = {"a_1": "target", "b_2": {"role": "other"}}
    rep = ingest(IG_PEOPLE, [{"path": "inbox", "platform": "instagram", "kind": "direct"}], tmp_path / "x.db", tmp_path, thr)
    assert rep[0]["owner"] == "阿明"
    con = sqlite3.connect(tmp_path / "x.db")
    kinds = dict(con.execute("SELECT chat_id,chat_kind FROM messages GROUP BY chat_id").fetchall())
    assert kinds == {"a_1": "direct", "b_2": "third_party", "c_3": "direct"}      # c_3 resolved by name 小猫
    roles = dict(con.execute("SELECT chat_id,role FROM threads").fetchall())
    assert roles == {"a_1": "target", "b_2": "other", "c_3": "target"}
    # without a mapping a placeholder counterpart stays unknown and is flagged
    rep = ingest(IG_PEOPLE, [{"path": "inbox", "platform": "instagram", "kind": "direct"}], tmp_path / "y.db", tmp_path)
    assert rep[0]["unknown_senders_in_direct"] == 2
    assert dict(sqlite3.connect(tmp_path / "y.db").execute("SELECT chat_id,role FROM threads").fetchall())["a_1"] == "unclassified"


def test_unmatched_thread_config_is_reported(tmp_path):
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "message_1.json").write_text(json.dumps(_ig_thread([("阿明", 1, "x")], owner="阿明")))
    ingest(IG_PEOPLE, [{"path": "t", "platform": "instagram"}], tmp_path / "x.db", tmp_path, {"nope_9": "spam"})
    assert sqlite3.connect(tmp_path / "x.db").execute("SELECT code FROM problems").fetchall() == [("thread_cfg_unmatched",)]
    with pytest.raises(ValueError):
        ingest(IG_PEOPLE, [], tmp_path / "z.db", tmp_path, {"t": "friend"})


def _wx(i, ts, text, sent, rt="text", sid=None, user=None, **kw):
    return {"id": f"message_0:Msg_x:{i}", "serverId": sid if sid is not None else 1000 + i, "createTime": ts,
            "createTimeText": "t", "renderType": rt, "isSent": sent, "isGroup": False,
            "senderUsername": user or ("wxid_me" if sent else "wxid_her"), "conversationUsername": "wxid_her",
            "content": text, "senderDisplayName": "me" if sent else "她", "quoteContent": kw.get("quote", "")}


def test_wechat_json_system_dupes_quote(tmp_path):
    msgs = [_wx(1, 1000, "你好？", True), _wx(2, 1060, "嗯", False, quote="你好？", rt="quote"),
            _wx(3, 1100, "你撤回了一条消息", False, rt="system"),          # isSent=false but it is MY recall notice
            _wx(4, 1200, "[图片]", False, rt="image"),
            _wx(5, 1300, "哈", True, sid=77), _wx(6, 1300, "哈", True, sid=78),   # real same-second repeat: kept
            _wx(7, 1400, "dup", True, sid=99), _wx(8, 1400, "dup", True, sid=99)]  # same serverId: dropped
    body = json.dumps({"messages": msgs}, ensure_ascii=False)
    p = tmp_path / "wx.json"
    p.write_text(body[body.index('"messages"'):body.rindex("}") + 1], encoding="utf-8")   # no leading "{"
    people = {"me": {"names": ["wxid_me"], "tz": "UTC"}, "target": {"names": ["wxid_her"], "tz": "UTC"}}
    rep = ingest(people, [{"path": "wx.json", "platform": "wechat", "kind": "direct"}], tmp_path / "x.db", tmp_path)[0]
    assert rep["wx_duplicates"] == 1 and rep["system_messages"] == 1 and rep["parsed"] == 7
    assert [x["code"] for x in rep["problems"]] == ["wx_missing_open_brace"]
    people_, rows = load(tmp_path / "x.db")
    by = {r["text"]: r for r in rows}
    assert by["你撤回了一条消息"]["role"] == "system" and by["你撤回了一条消息"]["type"] == "system"
    assert by["嗯"]["role"] == "target" and by["[图片]"]["type"] == "image" and by["哈"]["role"] == "me"
    assert sum(r["text"] == "哈" for r in rows) == 2 and sum(r["text"] == "dup" for r in rows) == 1
    T = compute(people_, rows)
    assert T["n_direct_msgs"] == 6 and T["system_messages_ignored"] == 1
    assert T["recalls"] == {"me": 1}                      # attributed correctly, yet not a turn
    assert sqlite3.connect(tmp_path / "x.db").execute("SELECT quote FROM messages WHERE text='嗯'").fetchone()[0] == "你好？"


# ---- time zones -------------------------------------------------------------------------------------
def test_tz_gap_is_not_silence():
    hk = _flat_prof([1, 2, 3, 4, 5, 6, 7, 8])         # HK sleep 01:00-09:00
    t0, t1 = _ts("2026-08-10T01:30", "Asia/Hong_Kong"), _ts("2026-08-10T09:05", "Asia/Hong_Kong")
    assert abs(TL.awake_seconds(t0, t1, hk, "Asia/Hong_Kong", 1, 14, grace_h=0) - 300) < 1


def test_dst_transition_la():
    la = _flat_prof([0, 1, 2, 3, 4, 5, 6])
    t0, t1 = _ts("2026-10-31T23:00", "America/Los_Angeles"), _ts("2026-11-01T08:00", "America/Los_Angeles")
    assert (t1 - t0).total_seconds() == 10 * 3600     # fall-back night has 8 real hours
    assert abs(TL.awake_seconds(t0, t1, la, "America/Los_Angeles", 1, 14, grace_h=0) - 2 * 3600) < 1


def test_hk_no_dst():
    hk = _flat_prof([0, 1, 2, 3, 4, 5, 6])
    t0, t1 = _ts("2026-03-07T23:00", "Asia/Hong_Kong"), _ts("2026-03-09T08:00", "Asia/Hong_Kong")
    assert abs(TL.awake_seconds(t0, t1, hk, "Asia/Hong_Kong", 1, 14, grace_h=0) - (33 - 14) * 3600) < 1


def test_tz_period_switch_and_awake_seconds():
    z = TL.PersonTZ("America/Los_Angeles", [{"from": "2026-06-01", "to": "2026-07-31", "tz": "Asia/Hong_Kong"}])
    u = lambda s: datetime.fromisoformat(s).replace(tzinfo=timezone.utc)
    assert z.name_at(u("2026-07-31T23:00")) == "Asia/Hong_Kong"          # `to` is inclusive (whole day)
    assert z.name_at(u("2026-08-01T00:00")) == "America/Los_Angeles" and z.name_at(u("2026-05-31T23:59")) == "America/Los_Angeles"
    # the same instants are asleep (LA 02:00) or awake (HK 17:00) depending on the period
    sleep = _flat_prof([0, 1, 2, 3, 4, 5, 6])
    in_hk = (u("2026-06-10T09:00"), u("2026-06-10T10:00"))     # HK 17:00-18:00
    in_la = (u("2026-09-10T09:00"), u("2026-09-10T10:00"))     # LA 02:00-03:00
    assert TL.awake_seconds(*in_hk, sleep, z, 1, 14, 0) == 3600
    assert TL.awake_seconds(*in_la, sleep, z, 1, 14, 0) < 100
    assert TL.awake_seconds(*in_la, sleep, "America/Los_Angeles", 1, 14, 0) < 100


def _people(extra=None, hours=range(0, 7)):
    p = {"me": {"names": ["a"], "tz": "UTC", "sleep_hours": list(hours)},
         "target": {"names": ["b"], "tz": "UTC", "sleep_hours": list(hours)}}
    p.update(extra or {})
    return p


def _rows(spec):
    """spec: [(iso utc, role, text)] -> rows as timeline.load() returns them."""
    out = []
    for i, (t, role, text) in enumerate(spec):
        dt_ = datetime.fromisoformat(t).replace(tzinfo=timezone.utc)
        out.append({"id": i + 1, "platform": "wechat", "chat_kind": "direct", "ts": dt_.isoformat(), "dt": dt_, "role": role,
                    "type": "text", "text": text, "call_secs": None, "unsent": 0, "chat_id": "c"})
    return out


def _chat_days(days, start_day=1, month="2026-03"):
    s = []
    for d in days:
        s += [(f"{month}-{d:02d}T10:00:00", "me", "在忙吗？"), (f"{month}-{d:02d}T10:01:00", "target", "好的"),
              (f"{month}-{d:02d}T15:00:00", "target", "吃了吗？"), (f"{month}-{d:02d}T15:02:00", "me", "好的")]
    return s


def _silences_of(T, who):
    return [s for s in T["silences"] if s["silent"] == who]


# a 15 day hole: she is asked "在吗？" before it and answers after it
HOLE = _chat_days(range(1, 6)) + [("2026-03-05T20:00:00", "me", "在吗？"), ("2026-03-20T10:05:00", "target", "在")] + \
    _chat_days(range(21, 26))


def test_silence_skips_auto_gap():
    T = compute(_people(), _rows(HOLE))
    assert [round(g["days"]) for g in T["coverage"]["auto"]] == [15]
    assert _silences_of(T, "target") == []                         # a probable export hole is not silence
    assert any(r["coverage_gap"] for r in T["reply_events"])
    assert T["latency"]["target"]["silence_threshold_awake_min"] == 30   # the 15 day "latency" did not inflate the p90


def test_silence_without_gap_detection_is_flagged():
    T = compute(_people({"suspect_gap_days": 30}), _rows(HOLE))    # control: detection off -> it IS a silence
    assert len(_silences_of(T, "target")) == 1 and T["coverage"]["auto"] == []


def test_confirmed_real_silence_is_silence():
    real = {"confirmed_real_silence": [{"from": "2026-03-05", "to": "2026-03-20", "evidence": "user"}]}
    T = compute(_people(real), _rows(HOLE))
    ev = _silences_of(T, "target")
    assert len(ev) == 1 and ev[0]["awake_hours"] > 100             # no suppression: the user vouches it was silence
    assert T["coverage"]["auto"] == [] and len(T["coverage"]["suppressed_by_confirmed_silence"]) == 1
    # a confirmed window that does not cover the hole does not suppress detection
    T = compute(_people({"confirmed_real_silence": [{"from": "2026-03-06", "to": "2026-03-10"}]}), _rows(HOLE))
    assert _silences_of(T, "target") == [] and len(T["coverage"]["auto"]) == 1


def test_declared_coverage_gap_shorter_than_threshold():
    spec = _chat_days(range(1, 6)) + [("2026-03-05T20:00:00", "me", "在吗？"), ("2026-03-09T10:05:00", "target", "在")] + \
        _chat_days(range(10, 15))                                   # 3.6 days: below the 7 day auto threshold
    T0 = compute(_people(), _rows(spec))
    assert len(_silences_of(T0, "target")) == 1 and T0["coverage"]["auto"] == []
    gap = {"coverage_gaps": [{"from": "2026-03-06", "to": "2026-03-08T12:00", "evidence": "never exported"}]}
    T1 = compute(_people(gap), _rows(spec))
    assert _silences_of(T1, "target") == [] and T1["coverage"]["declared"][0]["evidence"] == "never exported"


def test_tz_periods_used_for_local_time_in_compute():
    # me is in Hong Kong during March (tz_periods), LA afterwards: the offset to the target (HK) is 0 then 15/16h
    spec = _chat_days(range(1, 8), month="2026-03") + _chat_days(range(1, 8), month="2026-04")
    ppl = _people()
    ppl["me"]["tz"] = "America/Los_Angeles"
    ppl["target"]["tz"] = "Asia/Hong_Kong"
    ppl["me"]["tz_periods"] = [{"from": "2026-03-01", "to": "2026-03-31", "tz": "Asia/Hong_Kong"}]
    T = compute(ppl, _rows(spec))
    assert T["tz_gap_hours_seen"] == [0.0, 15.0] and T["tz_periods"]["me"][0]["tz"] == "Asia/Hong_Kong"
    ev = TL.local(datetime(2026, 3, 2, 10, tzinfo=timezone.utc), TL.PersonTZ("America/Los_Angeles", ppl["me"]["tz_periods"]))
    assert ev.endswith("18:00")


# ---- monthly sleep ----------------------------------------------------------------------------------
def test_infer_sleep_recovers_window_and_night_check():
    import random
    rnd = random.Random(1)
    z = ZoneInfo("Asia/Hong_Kong")
    times = [datetime(2026, 7, 1, tzinfo=z) + timedelta(days=d, hours=rnd.uniform(9, 25)) for d in range(60) for _ in range(40)]
    w = TL.hist_sleep(times)
    assert 60 <= w["start_min"] <= 120 and w["length_min"] >= 420 and w["night_plausible"] and w["flag"] is None
    # quiet 11:00-17:00 (work / class) and 03:00-06:00: the daytime hole is not sleep -> nocturnal 3h window, flagged
    hrs = [h + rnd.random() for h in list(range(6, 11)) + list(range(17, 24)) + [0, 1, 2] for _ in range(30)]
    w = TL.hist_sleep([datetime(2026, 7, 1, int(h), int(h % 1 * 59), tzinfo=z) for h in hrs])
    assert w["night_plausible"] and w["flag"] == "short_night" and 150 <= w["start_min"] <= 190


def test_monthly_sleep_with_thin_month_fallback():
    import random
    rnd = random.Random(3)
    spec = []
    for mo, days in (("2026-03", 28), ("2026-04", 28), ("2026-05", 3)):          # May is thin (< 80 msgs)
        for d in range(1, days + 1):
            for k in range(8):
                h = rnd.uniform(8, 24) if mo != "2026-04" else rnd.uniform(11, 26) % 24   # April shifts later
                t = datetime(2026, int(mo[-2:]), d, tzinfo=timezone.utc) + timedelta(hours=h)
                spec.append((t.replace(tzinfo=None).isoformat(), "me" if k % 2 else "target", "好呀"))
    ppl = {"me": {"names": ["a"], "tz": "UTC"}, "target": {"names": ["b"], "tz": "UTC"}}
    T = compute(ppl, _rows(sorted(spec)))
    a = T["awake"]["me"]
    src = {r["month"]: r["source"] for r in a["monthly_summary"]}
    assert src["2026-03"] == src["2026-04"] == "monthly" and src["2026-05"] == "overall_fallback"
    assert any(w["month"] == "2026-05" and w["code"] == "thin_month" for w in a["sleep_warnings"])
    m3, m4 = a["monthly"]["2026-03"], a["monthly"]["2026-04"]
    assert m3["night_plausible"] and m4["night_plausible"] and m3["hist_window"]["start_min"] < m4["hist_window"]["start_min"]


# ---- user narratives, alias table -------------------------------------------------------------------
def test_narratives_alias_table_and_mentions(tmp_path):
    (tmp_path / "w.csv").write_text("localId,Type,IsSender,CreateTime,StrContent\n0,1,1,1700000000,你认识laoli吗\n"
                                    "1,1,0,1700000100,李四吗\n", encoding="utf-8")
    people = {**PEOPLE, "third_parties": {"LAOLI": {"label": "laoli", "aliases": ["laoli", "李四", "ls"], "confirmed": True,
                                                  "evidence": "user 2026-12-02"}}}
    narr = [{"id": "N1", "window_from": "2026-08-25T07:41", "window_to": "2026-08-29T08:46", "event": "和好了",
             "confidence": 0.6, "known_at": "2026-12-03T05:19:38Z", "audience": "朋友", "corroboration": "8/25 聊天"}]
    ingest(people, [{"path": "w.csv", "platform": "wechat", "kind": "direct"}], tmp_path / "x.db", tmp_path, None, narr)
    con = sqlite3.connect(tmp_path / "x.db")
    row = con.execute("SELECT source,confidence,known_at,audience,corroboration FROM narratives").fetchone()
    assert row == ("user_recollection", 0.6, "2026-12-03T05:19:38Z", "朋友", "8/25 聊天")
    assert con.execute("SELECT count(*) FROM messages WHERE text='和好了'").fetchone()[0] == 0     # not a chat message
    assert {r[0] for r in con.execute("SELECT raw FROM alias WHERE person_id='LAOLI'")} == {"laoli", "李四", "ls"}
    assert con.execute("SELECT confirmed FROM alias WHERE raw='ls'").fetchone()[0] == 1
    p2, rows = load(tmp_path / "x.db")
    assert TL.alias_mentions(p2, rows)["LAOLI"]["n_msgs"] == 2
