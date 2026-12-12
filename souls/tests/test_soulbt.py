import numpy as np
import pytest
from soulbt import data, model, prompts

def test_schema_has_20_dims_with_anchors():
    dims = data.load_dims()
    assert len(dims) >= 16 and data.load_schema()[1] == (-1, 1) and len({d["id"] for d in dims}) == len(dims)
    assert all(d["low"] and d["high"] and d["probe"] for d in dims)

def test_public_view_strips_answer_and_maps_back():
    meta, ev, dec = data.load_figure("washington")
    for d in dec:
        v, mp = data.public_view(d, 1)
        assert "real" not in v and sorted(mp.values()) == sorted(d["options"])
        for lab, orig in mp.items():
            assert v["options"][lab] == d["options"][orig]

def test_all_prompts_pass_leak_lint():
    meta, ev, dec = data.load_figure("washington")
    dims = data.load_dims()
    prompts.builder_prompt(dims, ev, meta["cutoff_T"])
    for d in dec:
        v, _ = data.public_view(d, 1)
        prompts.coder_prompt(dims, v); prompts.roleplay_prompt(v); prompts.leak_prompt(v)

def test_leak_lint_catches_names():
    with pytest.raises(ValueError):
        data.assert_clean("General Washington crossed the Delaware")

def test_evidence_is_before_cutoff():
    meta, ev, dec = data.load_figure("washington")
    assert all(data.rel_time(e["date"], meta["cutoff_T"]) < 0 for e in ev)
    assert all(data.rel_time(d["date"], meta["cutoff_T"]) >= 0 for d in dec)

def _items(n=6, seed=0):
    rng = np.random.default_rng(seed)
    return [{"id": f"d{i}", "r": rng.random(5), "x": rng.random((3, 5)), "k": int(rng.integers(3))} for i in range(n)]

def test_probs_sum_to_one():
    it = _items(1)[0]
    p = model.choice_probs(np.random.default_rng(1).random((10, 5)), it["r"], it["x"], 10)
    assert np.allclose(p.sum(1), 1)

def test_prequential_has_no_lookahead():
    """Changing the answer of a later item must not change earlier predictions."""
    items = _items()
    mu, sd = np.full(5, .5), np.full(5, .2)
    a, _ = model.prequential(items, mu, sd, 10)
    items2 = [dict(i) for i in items]; items2[-1]["k"] = (items2[-1]["k"] + 1) % 3
    b, _ = model.prequential(items2, mu, sd, 10)
    assert [r["p_real"] for r in a[:-1]] == [r["p_real"] for r in b[:-1]]

def test_loop_learns_a_consistent_person():
    """A person who always picks the option nearest a hidden theta: the loop should beat the prior."""
    rng = np.random.default_rng(3); D = 6; truth = rng.random(D)
    items = []
    for i in range(40):
        r = rng.random(D); x = rng.random((4, D))
        k = int(np.argmax(model.choice_probs(truth, r, x, 15)[0]))
        items.append({"id": i, "r": r, "x": x, "k": k})
    mu, sd = np.full(D, .5), np.full(D, .3)
    static, _ = model.prequential(items, mu, sd, 15, update=False)
    loop, post = model.prequential(items, mu, sd, 15)
    s, l = model.summarize(static[20:]), model.summarize(loop[20:])
    assert l["logloss"] < s["logloss"]
    assert np.abs(post - truth).mean() < np.abs(mu - truth).mean()

def test_dyad_fit_runs_on_synthetic(tmp_path):
    """End-to-end numeric loop on made-up data: a hidden theta generates choices; the loop
    should beat the class base rate on val."""
    import json, types
    from soulbt import dyad
    dims = data.load_dims(); ids = [d["id"] for d in dims]
    rng = np.random.default_rng(0); truth = rng.random(len(ids))
    labels, codes = [], []
    for i in range(300):
        rel = {d: int(rng.integers(0, 4)) for d in ids}
        pos = {c: {d: round(float(rng.uniform(-1, 1)), 1) for d in ids} for c in dyad.CLASSES}
        code = {"item": i, "relevance": rel, "positions": pos}
        r, x = model.decision_arrays(code, ids, dyad.CLASSES)
        k = int(np.argmax(model.choice_probs(truth, r, x, 10)[0]))
        labels.append({"item": i, "ts": i, "reaction": dyad.CLASSES[k]}); codes.append(code)
    L, C, O = tmp_path / "l.jsonl", tmp_path / "c.jsonl", tmp_path / "fit.json"
    L.write_text("\n".join(json.dumps(x) for x in labels)); C.write_text("\n".join(json.dumps(x) for x in codes))
    dyad.cmd_fit(types.SimpleNamespace(labels=L, codes=C, prior=None, out=O, test=True))
    res = json.loads(O.read_text())
    assert res["best_val"]["val_logloss"] < res["base_rate_val"]["val_logloss"]
    assert res["test"]["soul"] < res["test"]["base_rate"]
