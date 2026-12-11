"""Load a self-report questionnaire (target's own answers) as claims.

Self-presentation, not behaviour: status 'self_report' (never served by as_of / snapshot defaults),
known_at NULL until the user says when it was posted/seen. Each item carries a cross-check against
behavioural data / verified claims: consistent | contradicted | mixed | no_data.
Usage: self_report.py KB_DB RAW_TXT CROSSCHECK_JSON
"""
import sys, json, sqlite3, datetime as dt
CONF = {'consistent': 0.6, 'mixed': 0.45, 'no_data': 0.4, 'contradicted': 0.25}

def load(c, raw_path, xc, known_at=None):
    cols = [r[1] for r in c.execute("PRAGMA table_info(claim)")]
    for col in ('crosscheck', 'crosscheck_note'):
        if col not in cols: c.execute(f"ALTER TABLE claim ADD COLUMN {col} TEXT")
    old_ids = [r[0] for r in c.execute("SELECT id FROM claim WHERE source_type='self_report' ORDER BY id")]
    c.execute("DELETE FROM claim WHERE source_type='self_report'")
    now = dt.datetime.now(dt.UTC).isoformat(timespec='seconds')
    n = 0
    for i, line in enumerate(open(raw_path, encoding='utf-8'), 1):
        line = line.strip()
        if not line or '：' not in line: continue
        q, a = line.split('：', 1)
        x = xc.get(str(i), {})
        verdict = x.get('verdict', 'no_data')
        c.execute("""INSERT INTO claim(id,subject,category,claim,evidence,quote,speaker,source_type,sarcasm_risk,needs_user,valid_from,
                     valid_to,known_at,ingested_at,status,verify_note,confidence,batch,crosscheck,crosscheck_note)
                     VALUES(?,'H',?,?,?,?,'H','self_report','low',0,NULL,NULL,?,?,'self_report',?,?,'self_report_v1',?,?)""",
                  (old_ids[n] if n < len(old_ids) else None, x.get('category', 'fact'), f'她自评：{q.rstrip("？?")} → {a}', json.dumps([f'SR{i}']), line, known_at, now,
                   'questionnaire item; self-presentation', CONF[verdict], verdict, x.get('note')))
        n += 1
    c.commit()
    return n

if __name__ == '__main__':
    c = sqlite3.connect(sys.argv[1])
    print(load(c, sys.argv[2], json.load(open(sys.argv[3], encoding='utf-8'))))
