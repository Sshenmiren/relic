import os, sys, json, io, zipfile, sqlite3, datetime as dt, random
from zoneinfo import ZoneInfo
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
import ingest as I, timeline as T

def ts(s, tz):
    return dt.datetime.fromisoformat(s).replace(tzinfo=ZoneInfo(tz)).timestamp()

def test_mojibake():
    assert I.fix_mojibake('Instagram ç\x94¨æ\x88·') == 'Instagram 用户'
    assert I.fix_mojibake('已经正常') == '已经正常'

def test_wechat_missing_brace():
    d, probs = I.load_wechat_json_text('\n  "messages": [\n {"a":1}\n ]\n}\n')
    assert d['messages'] == [{'a': 1}] and probs[0][0] == 'wx_missing_open_brace'

def test_ig_owner_ignores_placeholder():
    th = [{'participants': [{'name': 'Instagram 用户'}, {'name': '阿明'}]}] * 2
    assert I._ig_owner(th) == '阿明'

def test_ig_zip_skips_media(tmp_path):
    zp = tmp_path / 'ig.zip'
    with zipfile.ZipFile(zp, 'w') as z:
        z.writestr('t1/message_1.json', json.dumps({'participants': [{'name': 'me'}, {'name': 'Instagram ç\x94¨æ\x88·'}],
            'messages': [{'sender_name': 'me', 'timestamp_ms': 1000, 'content': 'hi'},
                         {'sender_name': 'Instagram ç\x94¨æ\x88·', 'timestamp_ms': 2000, 'photos': [{'uri': 'x'}]}]}))
        z.writestr('t1/photos/1.jpg', b'\xff\xd8 not really')
    c = I.connect(':memory:')
    I.ingest_instagram_zip(c, str(zp))
    rows = c.execute('select sender_raw,is_owner,kind,has_media from message order by ts').fetchall()
    assert rows == [('me', 1, 'text', 0), ('Instagram 用户', 0, 'media', 1)]
    assert c.execute("select code from problem").fetchone()[0] == 'media_skipped'

def _prof(tz, start_min, length_min):
    p = T.Profile('x', tz)
    w = {'start_min': start_min, 'length_min': length_min}
    p.overall = w
    return p

def test_tz_gap_is_not_silence():
    # HK girl asleep 01:00-09:00 HK. P writes at 01:30 HK, she answers 09:05 HK -> 5 awake minutes.
    hk = _prof('Asia/Hong_Kong', 60, 480)
    t0, t1 = ts('2026-08-10T01:30', 'Asia/Hong_Kong'), ts('2026-08-10T09:05', 'Asia/Hong_Kong')
    assert abs(T.awake_seconds(t0, t1, hk) - 300) < 1

def test_dst_transition_la():
    # LA sleep 00:00-07:00 local; across 2026-11-01 fall-back the night has 8 real hours.
    la = _prof('America/Los_Angeles', 0, 420)
    t0, t1 = ts('2026-10-31T23:00', 'America/Los_Angeles'), ts('2026-11-01T08:00', 'America/Los_Angeles')
    total = t1 - t0
    assert total == 10 * 3600
    assert abs(T.awake_seconds(t0, t1, la) - 2 * 3600) < 1   # 23-24 and 07-08 awake

def test_hk_no_dst():
    hk = _prof('Asia/Hong_Kong', 0, 420)
    t0, t1 = ts('2026-03-07T23:00', 'Asia/Hong_Kong'), ts('2026-03-09T08:00', 'Asia/Hong_Kong')
    assert abs(T.awake_seconds(t0, t1, hk) - (33 - 14) * 3600) < 1

def test_infer_sleep_recovers_window():
    random.seed(1)
    z = ZoneInfo('Asia/Hong_Kong')
    times = []
    for d in range(60):
        base = dt.datetime(2026, 7, 1, tzinfo=z) + dt.timedelta(days=d)
        for _ in range(40):
            h = random.uniform(9, 25)  # awake 09:00 -> 01:00
            times.append(base + dt.timedelta(hours=h))
    w = T.infer_sleep(times)
    assert 60 <= w['start_min'] <= 120 and w['length_min'] >= 420 and w['night_plausible']

def test_silence_uses_personal_p90_and_skips_gaps():
    lats = [{'replier': 'H', 'awake': a, 'coverage_gap': False} for a in range(1, 101)]
    lats.append({'replier': 'H', 'awake': 10 ** 7, 'coverage_gap': True})
    ev, thr = T.silence_events(lats)
    assert round(thr['H'], 1) == 90.1 and len(ev) == 10

def test_tz_period_switch():
    p = T.Profile('P', 'America/Los_Angeles', [{'from': '2026-06-01', 'to': '2026-07-31', 'tz': 'Asia/Hong_Kong'}])
    assert p.tz_at(ts('2026-07-01T12:00', 'UTC')) == 'Asia/Hong_Kong'
    assert p.tz_at(ts('2026-09-01T12:00', 'UTC')) == 'America/Los_Angeles'
