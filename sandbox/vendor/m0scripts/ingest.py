"""RELIC M0 ingest: chat exports -> SQLite.

Supported:
  - WeChat JSON export ({"messages":[...]} with createTime/senderUsername/isSent...),
    tolerant of a missing leading '{'.
  - Instagram DM export folders (message_*.json, latin-1 mojibake fixed).
Media files are never opened: only the fact that a message carried media is recorded.
"""
import json, sqlite3, os, glob, zipfile, io, re

SCHEMA = """
CREATE TABLE IF NOT EXISTS source(id INTEGER PRIMARY KEY, kind TEXT, path TEXT, owner TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS thread(id TEXT PRIMARY KEY, source_id INT, kind TEXT, title TEXT,
  counterpart_raw TEXT, status TEXT DEFAULT 'unclassified', note TEXT);
CREATE TABLE IF NOT EXISTS person(id TEXT PRIMARY KEY, label TEXT, tz TEXT);
CREATE TABLE IF NOT EXISTS alias(platform TEXT, raw TEXT, thread_id TEXT, person_id TEXT,
  evidence TEXT, confirmed INT DEFAULT 0, PRIMARY KEY(platform, raw, thread_id));
CREATE TABLE IF NOT EXISTS message(id TEXT PRIMARY KEY, thread_id TEXT, ts REAL, sender_raw TEXT,
  is_owner INT, kind TEXT, text TEXT, has_media INT, quote TEXT, extra TEXT);
CREATE INDEX IF NOT EXISTS m_ts ON message(thread_id, ts);
CREATE TABLE IF NOT EXISTS narrative(id TEXT PRIMARY KEY, window_from TEXT, window_to TEXT, event TEXT,
  actors TEXT, source TEXT, confidence REAL, known_at TEXT, raw TEXT);
CREATE TABLE IF NOT EXISTS problem(source_id INT, thread_id TEXT, code TEXT, detail TEXT);
"""

def connect(db):
    c = sqlite3.connect(db)
    c.executescript(SCHEMA)
    return c

def fix_mojibake(s):
    if not isinstance(s, str):
        return s
    try:
        return s.encode('latin-1').decode('utf-8')
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s

def _fix_all(o):
    if isinstance(o, str): return fix_mojibake(o)
    if isinstance(o, list): return [_fix_all(x) for x in o]
    if isinstance(o, dict): return {k: _fix_all(v) for k, v in o.items()}
    return o

def _add_source(c, kind, path, owner=None, note=None):
    cur = c.execute("INSERT INTO source(kind,path,owner,note) VALUES(?,?,?,?)", (kind, path, owner, note))
    return cur.lastrowid

def _problem(c, sid, tid, code, detail):
    c.execute("INSERT INTO problem VALUES(?,?,?,?)", (sid, tid, code, detail))

# ---------------- WeChat JSON ----------------
WX_MEDIA = {'image', 'video', 'voice', 'emoji', 'file'}

def load_wechat_json_text(raw):
    """Return (dict, problems). Repairs a missing outer '{'."""
    probs = []
    s = raw.lstrip('﻿')
    try:
        return json.loads(s), probs
    except json.JSONDecodeError:
        st = s.lstrip()
        if st.startswith('"messages"'):
            probs.append(('wx_missing_open_brace', 'file starts with "messages": without outer {; repaired'))
            return json.loads('{' + s), probs
        raise

def ingest_wechat_json(c, path):
    d, probs = load_wechat_json_text(open(path, encoding='utf-8').read())
    msgs = d['messages']
    owner = next((m['senderUsername'] for m in msgs if m.get('isSent')), None)
    sid = _add_source(c, 'wechat_json', os.path.basename(path), owner)
    for code, det in probs: _problem(c, sid, None, code, det)
    convs = {}
    for m in msgs: convs.setdefault(m['conversationUsername'], []).append(m)
    prefixes = sorted({m['id'].split(':')[0] for m in msgs})
    if len(prefixes) > 1:
        _problem(c, sid, None, 'wx_multi_chunk', 'id prefixes ' + ','.join(prefixes))
    seen = set()
    for conv, ms in convs.items():
        tid = f'wx:{conv}'
        names = {m['senderDisplayName'] for m in ms if not m.get('isSent')}
        c.execute("INSERT OR REPLACE INTO thread(id,source_id,kind,title,counterpart_raw) VALUES(?,?,?,?,?)",
                  (tid, sid, 'wechat', conv, '|'.join(sorted(names))))
        for m in ms:
            key = (m['serverId'], m['createTime'], m['content'])
            if key in seen:
                _problem(c, sid, tid, 'wx_duplicate', f"serverId {m['serverId']} at {m['createTimeText']}")
                continue
            seen.add(key)
            rt = m.get('renderType') or 'text'
            c.execute("INSERT OR REPLACE INTO message VALUES(?,?,?,?,?,?,?,?,?,?)", (
                m['id'], tid, float(m['createTime']), m['senderUsername'], 1 if m.get('isSent') else 0,
                rt, m.get('content') or m.get('title') or '', 1 if rt in WX_MEDIA else 0,
                m.get('quoteContent') or None,
                json.dumps({'display': m.get('senderDisplayName')}, ensure_ascii=False)))
    return sid

# ---------------- Instagram ----------------
def ig_kind(m):
    if 'call_duration' in m: return 'call'
    if any(k in m for k in ('photos', 'videos', 'audio_files', 'gifs', 'sticker')): return 'media'
    if 'share' in m: return 'share'
    if 'content' not in m: return 'unsent_or_empty'
    return 'text'

def ingest_instagram_thread(c, sid, tid, d, owner):
    d = _fix_all(d)
    parts = [p['name'] for p in d.get('participants', [])]
    cp = [p for p in parts if p != owner]
    c.execute("INSERT OR REPLACE INTO thread(id,source_id,kind,title,counterpart_raw) VALUES(?,?,?,?,?)",
              (tid, sid, 'instagram', d.get('title', ''), '|'.join(cp)))
    for i, m in enumerate(d.get('messages', [])):
        k = ig_kind(m)
        txt = m.get('content') or (m.get('share') or {}).get('share_text') or ''
        extra = {}
        if 'reactions' in m: extra['reactions'] = [r.get('reaction') for r in m['reactions']]
        if 'call_duration' in m: extra['call_duration'] = m['call_duration']
        c.execute("INSERT OR REPLACE INTO message VALUES(?,?,?,?,?,?,?,?,?,?)", (
            f'{tid}:{m["timestamp_ms"]}:{i}', tid, m['timestamp_ms'] / 1000.0, m['sender_name'],
            1 if m['sender_name'] == owner else 0, k, txt, 1 if k == 'media' else 0, None,
            json.dumps(extra, ensure_ascii=False) if extra else None))

IG_PLACEHOLDERS = {'Instagram 用户', 'Instagram User', '其他用户', 'Other user'}

def _ig_owner(threads):
    """Owner = the participant present in every thread."""
    sets = [set(p['name'] for p in _fix_all(d).get('participants', [])) for d in threads]
    common = (set.intersection(*sets) if sets else set()) - IG_PLACEHOLDERS
    if len(common) == 1: return common.pop()
    counts = {}
    for s in sets:
        for n in s - IG_PLACEHOLDERS: counts[n] = counts.get(n, 0) + 1
    return max(counts, key=counts.get) if counts else None

def ingest_instagram_zip(c, path):
    """Reads only message_*.json from the zip; media members are skipped unopened."""
    z = zipfile.ZipFile(path)
    jsons = [n for n in z.namelist() if re.search(r'message_\d+\.json$', n)]
    media = [n for n in z.namelist() if not n.endswith('/') and n not in jsons]
    by_thread = {}
    for n in jsons:
        by_thread.setdefault(n.rsplit('/', 1)[0], []).append(json.loads(z.read(n).decode('utf-8')))
    flat = [d for ds in by_thread.values() for d in ds]
    owner = _fix_all(_ig_owner(flat))
    sid = _add_source(c, 'instagram_zip', os.path.basename(path), owner,
                      f'{len(jsons)} json, {len(media)} media files skipped')
    if media:
        _problem(c, sid, None, 'media_skipped', f'{len(media)} media members ignored (not opened)')
    for folder, ds in by_thread.items():
        tid = 'ig:' + folder.rsplit('/', 1)[-1]
        for d in ds:
            ingest_instagram_thread(c, sid, tid, d, owner)
    return sid

def ingest_instagram_dir(c, root):
    files = glob.glob(os.path.join(root, '**', 'message_*.json'), recursive=True)
    flat = [json.load(open(f, encoding='utf-8')) for f in files]
    owner = _fix_all(_ig_owner(flat))
    sid = _add_source(c, 'instagram_dir', root, owner)
    for f, d in zip(files, flat):
        ingest_instagram_thread(c, sid, 'ig:' + os.path.basename(os.path.dirname(f)), d, owner)
    return sid

def ingest_path(c, path):
    if path.endswith('.zip'):
        return ingest_instagram_zip(c, path)
    if os.path.isdir(path):
        return ingest_instagram_dir(c, path)
    head = open(path, encoding='utf-8').read(400)
    if '"messages"' in head and ('createTime' in head or 'senderUsername' in head):
        return ingest_wechat_json(c, path)
    if '"participants"' in head or 'timestamp_ms' in head:
        d = json.load(open(path, encoding='utf-8'))
        owner = _fix_all(_ig_owner([d]))
        sid = _add_source(c, 'instagram_json', os.path.basename(path), owner)
        ingest_instagram_thread(c, sid, 'ig:' + os.path.basename(path), d, owner)
        return sid
    raise ValueError(f'unknown format: {path}')
