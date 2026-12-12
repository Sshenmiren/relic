import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
import ingest as I, kb as K

def _db():
    c = I.connect(':memory:'); K.connect  # schema
    c.executescript(K.SCHEMA)
    c.execute("INSERT INTO thread(id,source_id,kind,title,counterpart_raw,status) VALUES('wx:a',1,'wechat','a','h','dyad')")
    msgs = [('m1', 100.0, 'p', 1, '你周末去哪了'), ('m2', 200.0, 'h', 0, '哇你怎么猜到的！'), ('m3', 300.0, 'h', 0, '我住在海边'),
            ('m4', 5000.0, 'h', 0, '下个月回来再说')]
    for mid, ts, s, own, txt in msgs:
        c.execute("INSERT INTO message VALUES(?,?,?,?,?,?,?,?,?,?)", (mid, 'wx:a', ts, s, own, 'text', txt, 0, None, None))
    return c

def rid(c, mid): return c.execute("select rowid from message where id=?", (mid,)).fetchone()[0]

def test_verify_exact_neighbour_reject_and_speaker():
    c = _db()
    ok = {'evidence': [rid(c, 'm3')], 'quote': '海边', 'speaker': 'P'}
    h, note, ids, known = K.verify(c, ok)
    assert h == 'ok' and 'speaker_fixed' in note and ok['speaker'] == 'H' and ids == ['m3'] and known == 300.0
    nb = {'evidence': [rid(c, 'm1')], 'quote': '你怎么猜到', 'speaker': 'H'}
    assert K.verify(c, nb)[1].startswith('quote_in_neighbour')
    bad = {'evidence': [rid(c, 'm1')], 'quote': '我是外星人', 'speaker': 'H'}
    assert K.verify(c, bad)[0] == 'rejected'

def test_as_of_never_leaks_future(tmp_path):
    c = _db()
    f = tmp_path / 'c.json'
    f.write_text(json.dumps([
        {'subject': 'H', 'category': 'fact', 'claim': '她住在海边', 'evidence': [rid(c, 'm3')], 'quote': '海边', 'speaker': 'H',
         'source_type': 'self_statement', 'sarcasm_risk': 'low', 'needs_user': False, 'valid_from': '07-25'},
        {'subject': 'dyad', 'category': 'commitment', 'claim': '下个月再说', 'evidence': [rid(c, 'm4')], 'quote': '下个月回来再说', 'speaker': 'H',
         'source_type': 'self_statement', 'sarcasm_risk': 'low', 'needs_user': False, 'valid_from': '09-08'}], ensure_ascii=False))
    st = K.load_claims(c, [str(f)], 't')
    assert st == {'auto_verified': 2}
    assert [r[3] for r in K.as_of(c, 1000)] == ['她住在海边']
    assert len(K.as_of(c, 5000)) == 2
    assert all(r[6] <= 299 for r in K.as_of(c, 299)) and K.as_of(c, 299) == []

def test_sarcasm_goes_pending_and_scores_lower(tmp_path):
    c = _db()
    f = tmp_path / 'c.json'
    f.write_text(json.dumps([{'subject': 'H', 'category': 'fact', 'claim': '她养了猫', 'evidence': [rid(c, 'm2')], 'quote': '你怎么猜到',
        'speaker': 'H', 'source_type': 'self_statement', 'sarcasm_risk': 'high', 'needs_user': True, 'valid_from': '07-31'}], ensure_ascii=False))
    K.load_claims(c, [str(f)], 't')
    st, conf = c.execute("select status,confidence from claim").fetchone()
    assert st == 'pending_user' and conf == 0.4
    assert K.as_of(c, 10 ** 9) == []   # pending claims are not served to the predictor

def test_snapshot_jsonl(tmp_path):
    import snapshot as S
    p = tmp_path / 'c.jsonl'
    rows = [{'id': 'a', 'known_at': '2026-08-01T00:00:00Z', 'status': 'verified', 'confidence': 0.7, 'provenance': 'chat', 'subject': 'H'},
            {'id': 'b', 'known_at': '2026-09-01T00:00:00Z', 'status': 'verified', 'confidence': 0.7, 'provenance': 'chat', 'subject': 'H'},
            {'id': 'n', 'known_at': '2026-08-01T00:00:00Z', 'status': 'pending', 'confidence': 0.6, 'provenance': 'user_recollection', 'subject': 'dyad'},
            {'id': 'p', 'known_at': '2026-08-01T00:00:00Z', 'status': 'pending', 'confidence': 0.9, 'provenance': 'chat', 'subject': 'H'}]
    p.write_text('\n'.join(json.dumps(r) for r in rows))
    C = S.load(str(p))
    assert [c['id'] for c in S.as_of(C, '2026-08-15T00:00:00Z')] == ['a']
    assert {c['id'] for c in S.as_of(C, '2026-09-02T00:00:00Z')} == {'a', 'b'}
    assert {c['id'] for c in S.as_of(C, '2026-08-15T00:00:00Z', statuses=('verified', 'pending'), include_narratives=True)} == {'a', 'n', 'p'}
