"""隔离检查：会话时钟往后走多少天，模型看到的东西也不能越过截止时刻。"""
import os, re, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'config', 'people.json')
if not os.path.exists(_DATA):
    pytest.skip('需要 data/ 里的私有数据（relic_kb.db 等），仓库里不带', allow_module_level=True)
from sandbox import engine, backends

W = engine.World()
T = W.p_turn_ends[len(W.p_turn_ends) // 2]


def test_no_future_messages_or_claims_after_long_wait():
    S = engine.Session(W, T, seed=1)
    S.wait(30 * 86400)
    S.send('在吗')
    pkt = S.packet()
    future = [m for m in W.full.msgs if m.ts > T and m.text and len(m.text) >= 8]
    past = {m.text for m in W.full.msgs if m.ts <= T}
    leaked = [m.text for m in future if m.text in pkt and m.text not in past]
    assert not leaked, leaked[:3]
    cl = S.kb_cut.snapshot(S.now)
    assert cl and all(c.known_at <= T for c in cl)
    assert all(c.status != 'pending' for c in cl)
    assert not any(c.sarcasm_risk in ('high', 'medium') for c in cl)


def test_full_kb_is_packed():
    S = engine.Session(W, T, seed=1)
    S.send('在吗')
    n = len(S.kb.snapshot(T))
    sec = S.packet().split('## 已知背景')[1].split('\n## ')[0]
    assert sec.count('\n- ') >= n - 1


def test_latency_model_pinned():
    S = engine.Session(W, T, seed=1)
    S.send('在吗')
    a = S.stat._curves(S.now)
    S.wait(10 * 86400)
    assert S.stat._curves(S.now) is a


def test_forbidden_words_absent():
    S = engine.Session(W, T, seed=1)
    S.send('在吗')
    pkt = S.packet()
    for f in engine.FORBIDDEN:
        assert f not in pkt


def test_echo_roundtrip():
    S = engine.Session(W, T, seed=2)
    S.send('睡了吗')
    p = S.predict(backends.EchoBackend())
    assert p['llm']['examples'] and 0 <= p['stat']['p_reply_24h'] <= 1
    json.dumps(p)
    r = S.advance(pick=0)
    assert S.msgs()[-1].p == 'H' or not r['replied']
    S.undo(); S.undo()


def test_persona_as_of():
    early = [t for t in W.p_turn_ends if t < 1784658269.319][-1]
    late = [t for t in W.p_turn_ends if t > 1784658269.319 + 86400][0]
    assert engine.Session(W, early).persona is None
    S = engine.Session(W, late, seed=3)
    assert S.persona and S.persona['built_until'] <= S.cutoff
    seen = {}
    class Spy(backends.EchoBackend):
        def complete(self, system, user):
            seen['u'] = user
            return super().complete(system, user)
    S.send('在吗')
    S.predict(Spy())
    assert '你的小传' in seen['u'] and S.persona['text'][:30] in seen['u']
    assert '] 你: ' in seen['u']
    assert engine.Session(W, late, mode='plain').persona is None


def test_native_mode():
    late = [t for t in W.p_turn_ends if t > 1784658269.319 + 86400][0]
    S = engine.Session(W, late, seed=4, mode='native', native_n=200, native_actions=True)
    S.wait(5 * 86400)
    S.send('在吗')
    msgs = S.native_messages()
    assert msgs[0]['role'] == 'system' and msgs[-1]['role'] == 'user' and '在吗' in msgs[-1]['content']
    assert any(m['role'] == 'system' and '你的小传' in m['content'] for m in msgs[1:])
    assert '点个表情' in msgs[0]['content']
    roles = [m['role'] for m in msgs if m['role'] != 'system']
    assert all(a != b for a, b in zip(roles, roles[1:]))     # 连发已合并
    p = S.predict(backends.EchoBackend())
    assert len(p['llm']['examples']) == 3
    for i in range(3):
        S2 = engine.Session(W, late, seed=i, mode='native')
        S2.send('嗨'); S2.predict(backends.EchoBackend()); S2.advance(pick=0)
    from sandbox.native import strip_note_for_claude
    sys0, rest = strip_note_for_claude(msgs)
    assert rest[0]['role'] == 'user' and rest[-1]['role'] == 'system' and rest[-2]['role'] == 'user'
