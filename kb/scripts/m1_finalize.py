"""M1 finalize: apply independent verifier verdicts, normalize subjects, export contract JSONL.

Usage: m1_finalize.py KB_DB MERGED_DB THIRD_PARTIES_YAML VERDICT_GLOB OUT_DIR
"""
import sys, json, glob, sqlite3, datetime as dt, os, yaml

# 'unsupported' is not auto-rejected: the quote already passed the exact-match check, and verifier context is
# truncated (160 chars/line), so 'quote not visible' is often a packet artefact. Send it to the user instead.
ADJ = {'supported': 0.0, 'overreach': -0.15, 'sarcasm': -0.2, 'misread': -0.25, 'unsupported': -0.3}

def apply_verdicts(c, files):
    cols = [r[1] for r in c.execute("PRAGMA table_info(claim)")]
    for col in ('verdict', 'verdict_reason', 'original_claim'):
        if col not in cols: c.execute(f"ALTER TABLE claim ADD COLUMN {col} TEXT")
    n = {}
    for f in files:
        for v in json.load(open(f, encoding='utf-8')):
            row = c.execute("SELECT claim,status,confidence FROM claim WHERE id=?", (v['id'],)).fetchone()
            if not row or row[1] in ('rejected', 'user_narrative'): continue
            claim, status, conf = row
            verdict = v.get('verdict'); n[verdict] = n.get(verdict, 0) + 1
            adj = ADJ.get(verdict, -0.2)
            if adj is None or (verdict == 'misread' and not v.get('fix')):
                status, conf = 'rejected', 0.0
            else:
                conf = round(max(0.05, conf + adj), 2)
                if verdict != 'supported':
                    status = 'pending_user'
            new = v.get('fix') if verdict in ('overreach', 'misread', 'sarcasm') and v.get('fix') else claim
            c.execute("UPDATE claim SET verdict=?,verdict_reason=?,original_claim=?,claim=?,status=?,confidence=? WHERE id=?",
                      (verdict, v.get('reason'), claim if new != claim else None, new, status, conf, v['id']))
    c.commit()
    return n

def normalize_subjects(c, tp_path):
    tp = yaml.safe_load(open(tp_path, encoding='utf-8'))
    persons = tp.get('third_parties') or tp.get('persons') or tp
    amap = {}
    for pid, p in persons.items():
        for a in p.get('aliases', []): amap[a.lower()] = pid
    for a in (tp.get('owner_aliases') or []): amap[a.lower()] = 'P'   # owner's own names, from config
    for cid, s in c.execute("SELECT id,subject FROM claim").fetchall():
        k = (s or '').lower()
        if k in amap: c.execute("UPDATE claim SET subject=? WHERE id=?", (amap[k], cid))
    c.commit()

def id_map(kb, merged):
    """kb message.id -> (merged messages.id, src_ref)."""
    wx, ig = {}, {}
    for mid, chat, ref in merged.execute("SELECT id,chat_id,src_ref FROM messages"):
        tail = (ref or '').rsplit('#', 1)[-1]
        if ref and ref.split('#')[0].endswith('.json') and ':' in tail and 'Msg_' in tail: wx[tail] = (mid, ref)
        else: ig.setdefault((chat, tail), (mid, ref))
    def f(kid):
        if kid.startswith('ig:'):
            _, folder, ms, _i = kid.split(':')
            return ig.get((folder, ms))
        return wx.get(kid)
    return f

STATUS = {'auto_verified': 'verified', 'user_confirmed': 'verified', 'pending_user': 'pending',
          'rejected': 'retracted', 'user_narrative': 'pending', 'self_report': 'pending'}

def export(c, merged, out):
    m = id_map(c, merged)
    iso = lambda t: dt.datetime.fromtimestamp(t, dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ') if t is not None else None
    n = 0
    with open(os.path.join(out, 'claims.jsonl'), 'w', encoding='utf-8') as f:
        for r in c.execute("""SELECT id,claim,category,subject,valid_from,valid_to,known_at,confidence,status,source_type,evidence,
                              sarcasm_risk,verdict,verdict_reason,original_claim,quote,ingested_at,crosscheck,crosscheck_note FROM claim ORDER BY known_at"""):
            (cid, text, cat, subj, vf, vt, known, conf, st, srct, ev, sarc, verdict, vreason, orig, quote, ing, xc, xcn) = r
            prov = {'user_narrative': 'user_recollection', 'self_report': 'self_report'}.get(srct, 'chat')
            ids = json.loads(ev or '[]')
            mapped = [m(i) for i in ids] if prov == 'chat' else []
            fixd = lambda d: f'2026-{d}' if d and len(d) == 5 else d
            f.write(json.dumps({
                'id': f'c{cid}', 'text': text, 'kind': 'habit' if cat == 'pattern' else 'fact', 'category': cat,
                'subject': subj, 'valid_from': fixd(vf), 'valid_to': fixd(vt), 'known_at': iso(known),
                'confidence': conf, 'status': STATUS.get(st, 'pending'), 'status_detail': st, 'provenance': prov,
                'source_type': srct, 'sarcasm_risk': sarc, 'verifier': verdict, 'verifier_reason': vreason,
                'original_text': orig, 'quote': quote,
                'source_msg_ids': [x[0] for x in mapped if x], 'source_refs': [x[1] for x in mapped if x],
                'kb_msg_ids': ids if prov == 'chat' else [], 'narrative_ids': ids if prov != 'chat' else [],
                'ingested_at': ing, 'crosscheck': xc, 'crosscheck_note': xcn, 'supersedes': None}, ensure_ascii=False) + '\n')
            n += 1
    return n

if __name__ == '__main__':
    kbdb, mdb, tp, vglob, out = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    c = sqlite3.connect(kbdb)
    print('verdicts', apply_verdicts(c, sorted(glob.glob(vglob))))
    normalize_subjects(c, tp)
    print('exported', export(c, sqlite3.connect(mdb), out))
    print(c.execute("SELECT status,count(*),round(avg(confidence),2) FROM claim GROUP BY 1").fetchall())
