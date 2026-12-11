"""Load sources into SQLite and apply alias config. Usage: m0_load.py DB CONFIG_DIR SRC..."""
import sys, json, os
sys.path.insert(0, os.path.dirname(__file__))
from ingest import connect, ingest_path

def apply_config(c, cfg_dir):
    ppl = json.load(open(os.path.join(cfg_dir, 'people.json'), encoding='utf-8'))
    for pid, p in ppl['persons'].items():
        c.execute("INSERT OR REPLACE INTO person VALUES(?,?,?)", (pid, p['label'], p['tz']))
    c.execute("DELETE FROM alias")
    for a in ppl['aliases']:
        if a['platform'] == 'name':
            c.execute("INSERT OR REPLACE INTO alias VALUES('name',?,'*',?,?,1)", (a['raw'], a['person'], a['evidence']))
            continue
        for (tid,) in c.execute("SELECT DISTINCT thread_id FROM message m JOIN thread t ON t.id=m.thread_id WHERE m.sender_raw=? AND t.kind=?", (a['raw'], a['platform'])).fetchall():
            c.execute("INSERT OR REPLACE INTO alias VALUES(?,?,?,?,?,1)", (a['platform'], a['raw'], tid, a['person'], a['evidence']))
    lab = os.path.join(cfg_dir, 'thread_labels.json')
    if os.path.exists(lab):
        for tid, L in json.load(open(lab, encoding='utf-8')).items():
            c.execute("UPDATE thread SET status=?, note=? WHERE id=?", (L['status'], L.get('evidence'), tid))
            if L.get('handle'):
                c.execute("INSERT OR REPLACE INTO alias VALUES('instagram',?,?,?,?,0)", (L['handle'], tid, 'H' if L['status'] == 'dyad' else None, L.get('handle_evidence')))
            if L['status'] == 'dyad':
                for (raw,) in c.execute("SELECT DISTINCT sender_raw FROM message WHERE thread_id=? AND is_owner=0", (tid,)).fetchall():
                    c.execute("INSERT OR REPLACE INTO alias VALUES('instagram',?,?,?,?,?)", (raw, tid, 'H', L.get('evidence'), int(L.get('confirmed', 0))))
    nar = os.path.join(cfg_dir, 'narratives.json')
    c.execute("DELETE FROM narrative")
    if os.path.exists(nar):
        for n in json.load(open(nar, encoding='utf-8')):
            c.execute("INSERT INTO narrative VALUES(?,?,?,?,?,?,?,?,?)", (n['id'], n['window_from'], n['window_to'], n['event'],
                      ','.join(n.get('actors', [])), n['source'], n['confidence'], n['known_at'], json.dumps(n, ensure_ascii=False)))
    tpf = os.path.join(cfg_dir, 'third_parties.json')
    if os.path.exists(tpf):
        for pid, p in json.load(open(tpf, encoding='utf-8'))['persons'].items():
            c.execute("INSERT OR REPLACE INTO person VALUES(?,?,NULL)", (pid, p['label']))
            for a_ in p['aliases']:
                c.execute("INSERT OR REPLACE INTO alias VALUES('name',?,'*',?,?,?)", (a_, pid, p['evidence'], p['confirmed']))
    # WeChat thread with H is dyad
    c.execute("UPDATE thread SET status='dyad' WHERE kind='wechat' AND id IN (SELECT thread_id FROM alias WHERE person_id='H')")
    c.commit()

if __name__ == '__main__':
    db, cfg = sys.argv[1], sys.argv[2]
    if os.path.exists(db): os.remove(db)
    c = connect(db)
    for p in sys.argv[3:]: ingest_path(c, p)
    apply_config(c, cfg)
    for r in c.execute("SELECT t.id,t.kind,t.status,count(*),date(min(ts),'unixepoch'),date(max(ts),'unixepoch') FROM message m JOIN thread t ON t.id=m.thread_id GROUP BY t.id"): print(r)
