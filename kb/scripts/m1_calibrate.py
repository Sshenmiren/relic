"""Apply user spot-check grades and recalibrate confidence per status bucket.

grades json: [{"claim_id": int, "user": "ok|wrong|unsure|unknown"}]
- ok      -> status user_confirmed, confidence 0.95
- wrong   -> status rejected
- unsure/unknown -> unchanged status, counted as 0.5 in the bucket accuracy
Bucket accuracy uses a Beta(1,1) prior; every other claim in the bucket gets
confidence = 0.5*rule_confidence + 0.5*bucket_posterior_mean (shrinkage; sample is small).
Usage: m1_calibrate.py KB_DB GRADES_JSON
"""
import sys, json, sqlite3

def calibrate(c, grades):
    cols = [r[1] for r in c.execute("PRAGMA table_info(claim)")]
    if 'rule_confidence' not in cols:
        c.execute("ALTER TABLE claim ADD COLUMN rule_confidence REAL")
        c.execute("UPDATE claim SET rule_confidence=confidence")
    acc = {}
    for g in grades:
        st = c.execute("SELECT status FROM claim WHERE id=?", (g['claim_id'],)).fetchone()[0]
        v = {'ok': 1.0, 'wrong': 0.0}.get(g['user'], 0.5)
        a = acc.setdefault(st, [0.0, 0]); a[0] += v; a[1] += 1
    post = {st: (1 + s) / (2 + n) for st, (s, n) in acc.items()}
    for st, p in post.items():
        c.execute("UPDATE claim SET confidence=round(0.5*rule_confidence+0.5*?,2) WHERE status=?", (p, st))
    for g in grades:
        c.execute("UPDATE claim SET user_grade=? WHERE id=?", (g['user'], g['claim_id']))
        if g['user'] == 'ok':
            c.execute("UPDATE claim SET status='user_confirmed', confidence=0.95 WHERE id=?", (g['claim_id'],))
        elif g['user'] == 'wrong':
            c.execute("UPDATE claim SET status='rejected', confidence=0.0 WHERE id=?", (g['claim_id'],))
    c.commit()
    return {st: (round(p, 3), acc[st][1]) for st, p in post.items()}

if __name__ == '__main__':
    c = sqlite3.connect(sys.argv[1])
    print(calibrate(c, json.load(open(sys.argv[2], encoding='utf-8'))))
    print(c.execute("SELECT status,count(*),round(avg(confidence),2) FROM claim GROUP BY 1").fetchall())
