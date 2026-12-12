"""CLI.
  python -m soulbt.run prepare  --fig washington --out runs/pilot [--stage 1|2]
  python -m soulbt.run call     --out runs/pilot --task <name>      # DeepSeek, per item
  python -m soulbt.run score    --fig washington --out runs/pilot
Answers live in OUT/answers/<task>.json as {"<item id>": <json answer>, ...}
(builder answer: {"builder": {...}}). With the 'files' route an isolated agent reads
OUT/prompts/<task>.txt and writes that JSON."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
from . import data, prompts, model, backends

SEED = 7
SOUL_TASKS = ("soul", "inv_soul", "soul_mem")

def _views(dec):
    return [data.public_view(d, SEED) for d in dec]

def build_tasks(fig, out, stage, schema=None):
    meta, ev, dec = data.load_figure(fig)
    dims, scale = data.load_schema(schema); T = meta["cutoff_T"]
    mem = prompts.memory_block(ev, T)
    tasks = {}
    if stage == 1:
        tasks["builder"] = {"builder": prompts.builder_prompt(dims, ev, T)}
        tasks["coder"] = {v["id"]: prompts.coder_prompt(dims, v) for v, _ in _views(dec)}
        tasks["leak"] = {v["id"]: prompts.leak_prompt(v) for v, _ in _views(dec)}
        tasks["bare"] = {v["id"]: prompts.roleplay_prompt(v) for v, _ in _views(dec)}
        tasks["mem"] = {v["id"]: prompts.roleplay_prompt(v, memory_text=mem, months=data.rel_time(d["date"], T))
                        for (v, _), d in zip(_views(dec), dec)}
    else:
        b = json.loads((out / "answers/builder.json").read_text())["builder"]
        sc = {d["id"]: b["scores"][d["id"]]["score"] for d in dims}
        inv = {k: scale[0] + scale[1] - v for k, v in sc.items()}
        st, it = prompts.render_soul(dims, sc), prompts.render_soul(dims, inv)
        for (v, _), d in zip(_views(dec), dec):
            m = data.rel_time(d["date"], T)
            tasks.setdefault("soul", {})[v["id"]] = prompts.roleplay_prompt(v, soul_text=st, months=m)
            tasks.setdefault("inv_soul", {})[v["id"]] = prompts.roleplay_prompt(v, soul_text=it, months=m)
            tasks.setdefault("soul_mem", {})[v["id"]] = prompts.roleplay_prompt(v, soul_text=st, memory_text=mem, months=m)
    return tasks

def write_files(tasks, out):
    for name, items in tasks.items():
        data.dump(items, out / f"prompts/{name}.json")
        body = [f"### ITEM {k}\n{p}\n" for k, p in items.items()]
        head = (f"TASK {name}: {len(items)} independent items. Treat each item as if it were the only one; "
                "do not link items to each other. Do not use any tool except reading this file and writing "
                "your answer file; no web search. Output one JSON object mapping item id -> that item's JSON answer.\n\n")
        (out / f"prompts/{name}.txt").write_text(head + "\n".join(body), encoding="utf-8")

def call_deepseek(out, task, samples=1):
    items = json.loads((out / f"prompts/{task}.json").read_text())
    ans, tok = {}, [0, 0]
    for k, p in items.items():
        outs = []
        for s in range(samples):
            txt, a, b = backends.deepseek(p, temperature=0.7 if samples > 1 else 0.3)
            tok[0] += a; tok[1] += b; outs.append(backends.parse_json(txt))
        ans[k] = outs[0] if samples == 1 else {"samples": outs}
    data.dump(ans, out / f"answers/{task}.json")
    return tok

def _p_vec(ans, labels):
    pr = (ans or {}).get("probs", {})
    v = np.array([max(float(pr.get(l, 0)), 0) for l in labels]) + 1e-3
    return v / v.sum()

def score(fig, out, schema=None):
    meta, ev, dec = data.load_figure(fig)
    dims, scale = data.load_schema(schema); ids = [d["id"] for d in dims]
    views = _views(dec)
    A = lambda t: json.loads((out / f"answers/{t}.json").read_text()) if (out / f"answers/{t}.json").exists() else None
    res = {"figure_code": meta["code"], "n": len(dec), "conditions": {}, "per_item": {}}
    real_lab = {}
    for (v, mp), d in zip(views, dec):
        real_lab[d["id"]] = next(l for l, o in mp.items() if o == d["real"])
    # 1) uniform
    res["conditions"]["uniform"] = {"logloss": float(np.mean([math.log(len(d["options"])) for d in dec])),
                                    "acc": 1 / 4}
    # 2) LLM role-play conditions
    for t in ("bare", "mem") + SOUL_TASKS:
        a = A(t)
        if not a: continue
        ll, hit = [], []
        for v, mp in views:
            labs = sorted(v["options"]); p = _p_vec(a.get(v["id"]), labs)
            k = labs.index(real_lab[v["id"]])
            ll.append(-math.log(p[k])); hit.append(int(np.argmax(p) == k))
            res["per_item"].setdefault(v["id"], {})[t] = round(float(p[k]), 3)
        res["conditions"][t] = {"logloss": float(np.mean(ll)), "acc": float(np.mean(hit)), "ll_items": ll}
    # 3) leak probe
    lk = A("leak")
    if lk:
        name = meta["figure"].lower().split()[-1]
        who_hit, choice_hit = [], []
        for v, mp in views:
            g = lk.get(v["id"]) or {}
            top = " ".join(str(w[0]).lower() for w in (g.get("who") or [])[:3])
            who_hit.append(int(name in top))
            choice_hit.append(int(g.get("known_choice") == real_lab[v["id"]]))
            res["per_item"].setdefault(v["id"], {})["leak_who_top3"] = who_hit[-1]
            res["per_item"][v["id"]]["leak_knows_choice"] = choice_hit[-1]
        res["leak"] = {"identity_top3_rate": float(np.mean(who_hit)), "recalls_real_choice_rate": float(np.mean(choice_hit))}
    # 4) numeric soul model: prequential loop
    code, b = A("coder"), A("builder")
    if code and b:
        bare = A("bare")
        items = []
        for (v, mp), d in zip(views, dec):
            labs = sorted(v["options"]); r, x = model.decision_arrays(code[v["id"]], ids, labs, scale)
            it = {"id": v["id"], "r": r, "x": x, "k": labs.index(real_lab[v["id"]])}
            if bare and bare.get(v["id"]):
                it["logq"] = np.log(_p_vec(bare[v["id"]], labs))
            items.append(it)
        bld = b["builder"]
        mu, sd = model.prior_from_builder(bld, ids, 1.0, scale)
        num = {}
        default = dict(beta=10, strength=1.0, alpha=0.0)
        for nm, kw in {"num_static_prior": dict(update=False), "num_loop": {}}.items():
            mu_, sd_ = model.prior_from_builder(bld, ids, default["strength"], scale)
            rows, post = model.prequential(items, mu_, sd_, default["beta"], 0.0, **kw)
            num[nm] = {**model.summarize(rows), "ll_items": [-math.log(max(r_["p_real"], 1e-6)) for r_ in rows]}
            for r_ in rows: res["per_item"][r_["id"]][nm] = round(r_["p_real"], 3)
        inv_mu = 1 - mu
        rows, _ = model.prequential(items, inv_mu, sd, default["beta"], 0.0)
        num["num_loop_inverted_prior"] = model.summarize(rows)
        rows, _ = model.prequential(items, np.full(len(ids), .5), np.full(len(ids), .3), default["beta"], 0.0)
        num["num_loop_flat_prior"] = model.summarize(rows)
        best, table = model.tune([(items, bld, ids)], scale=scale)
        num["tuned_in_sample(optimistic)"] = best
        num["posterior_after_all"] = {i: round(scale[0] + float(v) * (scale[1] - scale[0]), 2) for i, v in zip(ids, post)}
        num["prior"] = {i: round(scale[0] + float(v) * (scale[1] - scale[0]), 2) for i, v in zip(ids, mu)}
        res["numeric"] = num
    # paired comparisons vs bare
    if "bare" in res["conditions"]:
        base = res["conditions"]["bare"]["ll_items"]
        cmp = {}
        for t, c in list(res["conditions"].items()) + [(k, v) for k, v in res.get("numeric", {}).items() if isinstance(v, dict) and "ll_items" in v]:
            if t != "bare" and "ll_items" in c:
                cmp[t] = model.paired_bootstrap(c["ll_items"], base)
        res["P(better_than_bare)"] = cmp
    data.dump(res, out / "score.json")
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--fig", default="washington")
    ap.add_argument("--out", required=True); ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--task"); ap.add_argument("--schema"); ap.add_argument("--samples", type=int, default=1)
    a = ap.parse_args(); out = Path(a.out)
    if a.cmd == "prepare":
        write_files(build_tasks(a.fig, out, a.stage, a.schema), out)
    elif a.cmd == "call":
        print("tokens in/out:", call_deepseek(out, a.task, a.samples))
    elif a.cmd == "score":
        r = score(a.fig, out, a.schema)
        print(json.dumps({k: v for k, v in r.items() if k != "per_item"}, indent=1, default=str)[:4000])

if __name__ == "__main__":
    main()
