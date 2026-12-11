"""RELIC M1: timeline knowledge base of evidence-linked claims.

Two clocks per claim:
  known_at    - story time (epoch) when the info became available inside the story
                (= latest cited message ts; for user narratives = end of their window).
  ingested_at - wall-clock time we learned it (user narration time etc.).
Isolation: as_of(T) only ever returns claims with known_at <= T, so a predictor
evaluated at story time T cannot see the future.
"""
import json, sqlite3, re, os, glob, datetime as dt

SCHEMA = """
CREATE TABLE IF NOT EXISTS claim(
  id INTEGER PRIMARY KEY, subject TEXT, category TEXT, claim TEXT,
  evidence TEXT, quote TEXT, speaker TEXT, source_type TEXT, sarcasm_risk TEXT,
  needs_user INT, valid_from TEXT, valid_to TEXT, known_at REAL, ingested_at TEXT,
  status TEXT, verify_note TEXT, confidence REAL, batch TEXT, user_grade TEXT);
CREATE INDEX IF NOT EXISTS c_known ON claim(known_at);
"""
BASE = {'observed': 0.8, 'self_statement': 0.7, 'h_report': 0.55, 'p_report': 0.5,
        'user_narrative': 0.6, 'user_confirmed': 0.95}
SARC = {'low': 0.0, 'med': -0.15, 'high': -0.3}
YEAR = 2026

def norm(s):
    return re.sub(r'\s+', '', s or '')

def connect(db):
    c = sqlite3.connect(db); c.executescript(SCHEMA); return c

def _msg(c, rid):
    return c.execute("SELECT m.rowid,m.id,m.ts,m.is_owner,m.text,t.status FROM message m JOIN thread t ON t.id=m.thread_id WHERE m.rowid=?", (rid,)).fetchone()

def verify(c, cl):
    """Return (status_hint, note, evidence_ids, known_at). Locates quote in cited msgs, then neighbours."""
    q = norm(cl.get('quote'))
    ev = [e for e in cl.get('evidence', []) if isinstance(e, int)]
    msgs = [m for m in (_msg(c, e) for e in ev) if m and m[5] == 'dyad']
    if not msgs:
        return 'rejected', 'evidence ids missing/not dyad', [], None
    if len(q) < 2:
        return 'rejected', 'no quote', [m[1] for m in msgs], max(m[2] for m in msgs)
    hit = next((m for m in msgs if q in norm(m[4])), None)
    note = 'exact'
    if hit is None:  # look +-5 rows around cited ids
        for e in ev:
            for r in c.execute("SELECT m.rowid,m.id,m.ts,m.is_owner,m.text,t.status FROM message m JOIN thread t ON t.id=m.thread_id WHERE m.rowid BETWEEN ? AND ? AND t.status='dyad'", (e - 5, e + 5)):
                if q in norm(r[4]): hit = r; break
            if hit: break
        if hit:
            note = 'quote_in_neighbour'; msgs.append(hit)
    if hit is None:
        return 'rejected', 'quote_not_found', [m[1] for m in msgs], max(m[2] for m in msgs)
    sp = 'P' if hit[3] else 'H'
    if cl.get('speaker') and cl['speaker'] != sp:
        note += f';speaker_fixed {cl["speaker"]}->{sp}'; cl['speaker'] = sp
    return 'ok', note, [m[1] for m in msgs], max(m[2] for m in msgs)

def score(cl, note):
    s = BASE.get(cl.get('source_type'), 0.5) + SARC.get(cl.get('sarcasm_risk'), -0.1)
    if 'neighbour' in note: s -= 0.05
    s += min(0.15, 0.05 * cl.get('_corrob', 0))
    return round(max(0.05, min(0.95, s)), 2)

def _bigrams(s):
    s = norm(s); return {s[i:i + 2] for i in range(len(s) - 1)}

def corroborate(claims):
    for i, a in enumerate(claims):
        ba = _bigrams(a['claim']); n = 0
        for j, b in enumerate(claims):
            if i == j or a['subject'] != b['subject'] or a['category'] != b['category']: continue
            bb = _bigrams(b['claim'])
            if ba and bb and len(ba & bb) / len(ba | bb) >= 0.5 and set(a['evidence']) != set(b['evidence']): n += 1
        a['_corrob'] = n

def load_claims(c, files, batch, now=None):
    now = now or dt.datetime.now(dt.UTC).isoformat(timespec='seconds')
    allc = []
    for f in files:
        try: allc += json.load(open(f, encoding='utf-8'))
        except Exception as e: print('bad json', f, e)
    corroborate(allc)
    stats = {}
    for cl in allc:
        hint, note, ids, known = verify(c, cl)
        if hint == 'rejected': status = 'rejected'
        elif cl.get('needs_user') or cl.get('sarcasm_risk') == 'high': status = 'pending_user'
        else: status = 'auto_verified'
        stats[status] = stats.get(status, 0) + 1
        c.execute("""INSERT INTO claim(subject,category,claim,evidence,quote,speaker,source_type,sarcasm_risk,needs_user,
                     valid_from,valid_to,known_at,ingested_at,status,verify_note,confidence,batch) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                  (cl.get('subject'), cl.get('category'), cl.get('claim'), json.dumps(ids, ensure_ascii=False), cl.get('quote'),
                   cl.get('speaker'), cl.get('source_type'), cl.get('sarcasm_risk'), int(bool(cl.get('needs_user'))),
                   cl.get('valid_from'), cl.get('valid_to'), known, now, status, note, score(cl, note) if hint == 'ok' else 0.0, batch))
    c.commit()
    return stats

def load_narratives(c, path, now=None):
    for n in json.load(open(path, encoding='utf-8')):
        end = dt.datetime.fromisoformat(n['window_to']).replace(tzinfo=dt.UTC).timestamp()
        c.execute("""INSERT INTO claim(subject,category,claim,evidence,quote,speaker,source_type,sarcasm_risk,needs_user,
                     valid_from,valid_to,known_at,ingested_at,status,verify_note,confidence,batch) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                  ('dyad', 'event', n['event'], json.dumps([n['id']]), None, 'user', 'user_narrative', 'low', 0,
                   n['window_from'][:10], None, end, n['known_at'], 'user_narrative', n.get('note'), n['confidence'], 'narrative'))
    c.commit()

def as_of(c, t, min_conf=0.0, statuses=('auto_verified', 'user_confirmed')):
    """Claims visible at story time t (epoch). Never returns anything with known_at > t.
    Per PLAN.md, user-provided material without a chat source (user_narrative) is excluded from
    backtests by default; pass statuses=(..., 'user_narrative') for live (non-backtest) use."""
    q = f"SELECT id,subject,category,claim,confidence,status,known_at FROM claim WHERE known_at<=? AND confidence>=? AND status IN ({','.join('?' * len(statuses))}) ORDER BY known_at"
    return c.execute(q, (t, min_conf, *statuses)).fetchall()
