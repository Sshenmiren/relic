"""Export compact text chunks for LLM labeling (sub-agents). Usage: export_chunks.py DB OUTDIR"""
import sys, os, sqlite3, datetime as dt, json
from zoneinfo import ZoneInfo
LA, HK = ZoneInfo('America/Los_Angeles'), ZoneInfo('Asia/Hong_Kong')
BIG = json.load(open(os.environ['RELIC_THREAD_TAGS'], encoding='utf-8')) if os.environ.get('RELIC_THREAD_TAGS') else {}  # {thread_id: short tag}, see kb/config.example/thread_tags.json
def line(r, tag):
    ts, raw, own, kind, text, quote = r
    u = dt.datetime.fromtimestamp(ts, dt.UTC)
    who = 'P' if own else 'X'
    t = (text or '').replace('\n', ' / ')
    if kind in ('image','video','voice','emoji','media','file'): t = f'[{kind}] ' + t
    elif kind not in ('text',): t = f'[{kind}] ' + t
    if quote: t += f'  «引用:{quote[:40]}»'
    return f"{u.astimezone(LA):%m-%d %H:%M}LA|{u.astimezone(HK):%H:%M}HK {tag} {who}: {t[:300]}"
db, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
c = sqlite3.connect(db)
q = "SELECT ts,sender_raw,is_owner,kind,text,quote FROM message WHERE thread_id=? ORDER BY ts"
# small threads -> one classification file
with open(f'{out}/small_threads.txt','w') as f:
    for (tid,n) in c.execute("SELECT thread_id,count(*) FROM message WHERE thread_id LIKE 'ig:%' GROUP BY 1").fetchall():
        rows = c.execute(q,(tid,)).fetchall()
        f.write(f"\n===== THREAD {tid} ({n} msgs) =====\n")
        sel = rows if n <= 60 else rows[:40] + [None] + rows[n//2-20:n//2+20] + [None] + rows[-40:]
        for r in sel: f.write(('   ...(skipped)...' if r is None else line(r,'')) + '\n')
# big threads merged, weekly chunks (LA week)
allr = []
for tid, tag in BIG.items():
    allr += [(r, tag) for r in c.execute(q,(tid,)).fetchall()]
allr.sort(key=lambda x: x[0][0])
chunks = {}
for r, tag in allr:
    d = dt.datetime.fromtimestamp(r[0], dt.UTC).astimezone(LA).date()
    wk = d - dt.timedelta(days=d.weekday())
    chunks.setdefault(str(wk), []).append(line(r, tag))
idx = []
for wk, ls in sorted(chunks.items()):
    with open(f'{out}/week_{wk}.txt','w') as f: f.write('\n'.join(ls) + '\n')
    idx.append((wk, len(ls), sum(len(l) for l in ls)))
json.dump(idx, open(f'{out}/index.json','w'))
for i in idx: print(*i)
print('total chars', sum(i[2] for i in idx))
