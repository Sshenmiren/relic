"""Export dyad messages with stable row ids for claim extraction. Usage: export_ids.py DB OUTDIR [max_chars]"""
import sys, os, sqlite3, datetime as dt, json
from zoneinfo import ZoneInfo
LA, HK = ZoneInfo('America/Los_Angeles'), ZoneInfo('Asia/Hong_Kong')
TAGS = json.load(open(os.environ['RELIC_THREAD_TAGS'], encoding='utf-8')) if os.environ.get('RELIC_THREAD_TAGS') else {}  # {thread_id: short tag}, see kb/config.example/thread_tags.json
db, out = sys.argv[1:3]; mx = int(sys.argv[3]) if len(sys.argv) > 3 else 40000
os.makedirs(out, exist_ok=True)
c = sqlite3.connect(db)
rows = c.execute("""SELECT m.rowid,m.ts,m.thread_id,m.is_owner,m.kind,m.text,m.quote FROM message m JOIN thread t ON t.id=m.thread_id
                    WHERE t.status='dyad' AND m.kind NOT IN ('system') ORDER BY m.ts""").fetchall()
parts, cur, size = [], [], 0
def flush():
    global cur, size
    if cur:
        fn = f'{out}/p{len(parts):02d}.txt'; open(fn, 'w').write(''.join(cur)); parts.append(fn); cur, size = [], 0
for rid, ts, th, own, kind, text, quote in rows:
    u = dt.datetime.fromtimestamp(ts, dt.UTC)
    t = (text or '').replace('\n', ' / ')
    if kind not in ('text',): t = f'[{kind}] ' + t
    if quote: t += f'  «引用:{quote[:40]}»'
    l = f"#{rid} {u.astimezone(LA):%m-%d %H:%M}LA|{u.astimezone(HK):%H:%M}HK {TAGS.get(th, th[-6:])} {'P' if own else 'H'}: {t[:400]}\n"
    if size + len(l) > mx: flush()
    cur.append(l); size += len(l)
flush()
print(len(parts), 'parts')
