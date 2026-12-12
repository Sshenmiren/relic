"""Soul loop on a private dyad (see ../DYAD.md). Reads private data from paths given on the
command line; writes nothing into the repo.

  python -m soulbt.dyad code   --labels L.jsonl --db bt.db --codes CODES.jsonl [--limit N] [--workers 8]
  python -m soulbt.dyad prior  --profile-src SELF_REPORT.md --claims claims.jsonl --labels L.jsonl --out PRIOR.json
  python -m soulbt.dyad fit    --labels L.jsonl --codes CODES.jsonl --prior PRIOR.json --out FIT.json [--test]

`code` is resumable: items already in CODES are skipped (shared cache, never re-coded).
"""
from __future__ import annotations
import argparse, json, math, sqlite3, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from . import data, model, backends

CLASSES = ["cold", "deflect", "alt", "accept", "warm"]
CLASS_DEF = {
    "cold": "B replies but cold, curt, sarcastic or pushing A away.",
    "deflect": "B replies but sidesteps what A said: changes topic, brushes it off, answers minimally.",
    "alt": "B engages but proposes something different from what A wanted (another plan, time, framing).",
    "accept": "B takes up what A said in a normal, cooperative way.",
    "warm": "B responds with clear extra warmth, affection or enthusiasm.",
}

def split_bounds(n, fr=(0.6, 0.2)):
    a = int(n * fr[0]); b = int(n * (fr[0] + fr[1]))
    return a, b

def load_labels(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    rows.sort(key=lambda r: r["ts"])
    return [r for r in rows if r["reaction"] in CLASSES]

def _fmt(m):
    who = "A" if m["is_owner"] else "B"
    t = (m["text"] or f"[{m['kind']}]").replace("\n", " ")[:300]
    return f"{who}: {t}"

def contexts(rows, db, k=10):
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True); c.row_factory = sqlite3.Row
    out = {}
    for r in rows:
        ms = [dict(c.execute("select * from message where id=?", (i,)).fetchone()) for i in r["p_msg_ids"]]
        t0 = min(m["ts"] for m in ms)
        prev = [dict(x) for x in c.execute(
            "select * from message where ts < ? and kind != 'system' order by ts desc limit ?", (t0, k))][::-1]
        out[r["item"]] = {"before": "\n".join(_fmt(m) for m in prev), "turn": "\n".join(_fmt(m) for m in ms)}
    return out

def coder_prompt(dims, ctx):
    traits = "\n".join(f"- {d['id']} ({d['name']}): -1 = {d['low']} +1 = {d['high']}" for d in dims)
    cls = "\n".join(f"- {k}: {v}" for k, v in CLASS_DEF.items())
    return f"""Two people, A and B, are chatting. A has just sent the turn below. B is about to reply.

Traits (-1..+1, 0 = no lean):
{traits}

B's possible reaction types:
{cls}

Earlier messages:
{ctx['before']}

A's turn:
{ctx['turn']}

For THIS moment, which traits would push B toward one reaction type rather than another?
Give relevance 0..3 for each trait (0 = irrelevant here), and for each reaction type the trait
value a person would need for that reaction to be their most natural reply (-1..+1, one decimal;
only for traits with relevance >= 1). Do not guess what B actually did. JSON only:
{{"relevance": {{"<trait>": int, ...}}, "positions": {{"cold": {{"<trait>": float, ...}}, "deflect": {{...}}, "alt": {{...}}, "accept": {{...}}, "warm": {{...}}}}}}"""

def cmd_code(a):
    dims, _ = data.load_schema(); rows = load_labels(a.labels)
    if a.limit: rows = rows[: a.limit]
    codes = Path(a.codes); done = set()
    if codes.exists():
        done = {json.loads(l)["item"] for l in open(codes, encoding="utf-8")}
    todo = [r for r in rows if r["item"] not in done]
    ctx = contexts(todo, a.db)
    lock = threading.Lock(); tok = [0, 0]
    def work(r):
        txt, i, o = backends.deepseek(coder_prompt(dims, ctx[r["item"]]), temperature=0.2, max_tokens=1500)
        js = backends.parse_json(txt)
        with lock:
            tok[0] += i; tok[1] += o
            if js:
                with open(codes, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"item": r["item"], "schema": "v0.2", "coder": "deepseek", **js}, ensure_ascii=False) + "\n")
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print(f"coded {len(todo)} items; tokens in {tok[0]} out {tok[1]}")

def prior_prompt(dims, self_report, claims):
    traits = "\n".join(f"- {d['id']} ({d['name']}): -1 = {d['low']} +1 = {d['high']}" for d in dims)
    return f"""Score person H on each trait from the material below. Where H's self-description and
H's observed behavior disagree, trust the behavior.

Traits (-1..+1):
{traits}

H's self-report, already checked against chat behavior:
{self_report}

Verified facts about H (each known at the date shown):
{claims}

JSON only: {{"scores": {{"<trait>": {{"score": float, "conf": float 0..1}}, ...}}}}"""

def cmd_prior(a):
    dims, _ = data.load_schema(); rows = load_labels(a.labels)
    tr_end = rows[split_bounds(len(rows))[0] - 1]["ts"]
    from datetime import datetime, timezone
    cut = datetime.fromtimestamp(tr_end, timezone.utc).isoformat()
    cl = [json.loads(l) for l in open(a.claims, encoding="utf-8")]
    cl = [c for c in cl if c.get("subject") == "H" and c.get("status") == "verified" and c.get("known_at", "9") <= cut]
    txt = "\n".join(f"[{c['known_at'][:10]}] {c['text']}" for c in cl)
    p = prior_prompt(dims, Path(a.profile_src).read_text(encoding="utf-8"), txt)
    out, i, o = backends.deepseek(p, temperature=0.2, max_tokens=3000)
    data.dump({"cut": cut, "n_claims": len(cl), "tokens": [i, o], "builder": backends.parse_json(out)}, a.out)
    print("claims", len(cl), "tokens", i, o)

# ---------- numeric loop with class intercepts + drift ----------

def items_from(rows, codes, ids):
    out = []
    for r in rows:
        c = codes.get(r["item"])
        if not c: continue
        rr, x = model.decision_arrays(c, ids, CLASSES, (-1, 1))
        out.append({"id": r["item"], "r": rr, "x": x, "k": CLASSES.index(r["reaction"])})
    return out

def run_loop(items, mu, sd, beta, b, drift, seed=0, belief=None, update=True):
    bel = belief or model.Belief(mu, sd, n=2000, seed=seed)
    rows = []
    for it in items:
        p = bel.predict(it["r"], it["x"], beta, logq=b, alpha=1.0)
        rows.append({"id": it["id"], "p_real": float(p[it["k"]]), "hit": int(np.argmax(p) == it["k"]), "probs": p.tolist()})
        if update:
            bel.update(it["r"], it["x"], it["k"], beta, logq=b, alpha=1.0)
            if drift:
                bel.p = np.clip(bel.p + bel.rng.normal(0, drift, bel.p.shape), 0, 1)
    return rows, bel

def base_rate(train):
    cnt = np.array([sum(1 for it in train if it["k"] == k) for k in range(len(CLASSES))]) + 1.0
    return np.log(cnt / cnt.sum())

def cmd_fit(a):
    dims, scale = data.load_schema(); ids = [d["id"] for d in dims]
    rows = load_labels(a.labels)
    codes = {json.loads(l)["item"]: json.loads(l) for l in open(a.codes, encoding="utf-8")}
    i1, i2 = split_bounds(len(rows))
    tr, va, te = items_from(rows[:i1], codes, ids), items_from(rows[i1:i2], codes, ids), items_from(rows[i2:], codes, ids)
    b = base_rate(tr)
    if a.prior and Path(a.prior).exists():
        mu0, sd0 = model.prior_from_builder(json.load(open(a.prior))["builder"], ids, 1.0, scale)
    else:
        mu0, sd0 = np.full(len(ids), .5), np.full(len(ids), .3)
    res = {"n": [len(tr), len(va), len(te)], "grid": []}
    ll = lambda rs: -float(np.mean([math.log(max(r["p_real"], 1e-6)) for r in rs]))
    # baseline: base rate only (beta = 0)
    for beta in [0, 1, 3, 10]:
        for drift in [0, .005, .02]:
            for s in [0.5, 1, 2]:
                if beta == 0 and (drift or s != 1): continue
                _, bel = run_loop(tr, mu0, sd0 / s, beta, b, drift)
                vrows, _ = run_loop(va, None, None, beta, b, drift, belief=bel)
                res["grid"].append({"beta": beta, "drift": drift, "strength": s, "val_logloss": ll(vrows),
                                    "val_acc": float(np.mean([r["hit"] for r in vrows])), "_v": [-math.log(max(r["p_real"], 1e-6)) for r in vrows]})
    base = next(g for g in res["grid"] if g["beta"] == 0)
    best = min(res["grid"], key=lambda g: g["val_logloss"])
    res["base_rate_val"] = {k: base[k] for k in ("val_logloss", "val_acc")}
    res["best_val"] = {k: best[k] for k in ("beta", "drift", "strength", "val_logloss", "val_acc")}
    res["P(best beats base rate on val)"] = model.paired_bootstrap(best["_v"], base["_v"])
    gain = np.array(base["_v"]) - np.array(best["_v"])
    res["gate_passed"] = bool(res["P(best beats base rate on val)"] >= .9 and gain.mean() >= 2 * gain.std(ddof=1) / math.sqrt(len(gain)))
    if a.test:
        _, bel = run_loop(tr + va, mu0, sd0 / best["strength"], best["beta"], b, best["drift"])
        trows, _ = run_loop(te, None, None, best["beta"], b, best["drift"], belief=bel)
        _, bel0 = run_loop(tr + va, mu0, sd0, 0, b, 0)
        brows, _ = run_loop(te, None, None, 0, b, 0, belief=bel0)
        res["test"] = {"soul": ll(trows), "base_rate": ll(brows),
                       "P(soul better)": model.paired_bootstrap([-math.log(max(r["p_real"], 1e-6)) for r in trows],
                                                                 [-math.log(max(r["p_real"], 1e-6)) for r in brows]),
                       "per_item": {r["id"]: r["probs"] for r in trows}}
        res["posterior"] = {i: round(-1 + 2 * float(v), 2) for i, v in zip(ids, bel.mean())}
    for g in res["grid"]: g.pop("_v")
    data.dump(res, a.out)
    print(json.dumps({k: v for k, v in res.items() if k not in ("grid", "test")}, indent=1))
    if "test" in res: print("test", {k: v for k, v in res["test"].items() if k != "per_item"})

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd")
    for f in ("--labels", "--db", "--codes", "--prior", "--out", "--profile-src", "--claims"):
        ap.add_argument(f)
    ap.add_argument("--limit", type=int); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    {"code": cmd_code, "prior": cmd_prior, "fit": cmd_fit}[a.cmd](a)

if __name__ == "__main__":
    main()
