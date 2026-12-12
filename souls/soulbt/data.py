"""Load schema / figures; strip answers; leak lint; relative time."""
from __future__ import annotations
import json, random, re
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

SCHEMA = ROOT / "schema/soul_dims.yaml"

def load_schema(path=None):
    """-> (dims, scale). Default = current schema; pass schema/soul_dims_v0.1.yaml for pilot 1."""
    d = yaml.safe_load(open(path or SCHEMA, encoding="utf-8"))
    return [dim for g in d["groups"].values() for dim in g], tuple(d["scale"])

def load_dims(path=None):
    return load_schema(path)[0]

def load_figure(name):
    base = ROOT / "figures" / name
    meta = yaml.safe_load(open(base / "meta.yaml", encoding="utf-8"))
    ev = yaml.safe_load(open(base / "evidence.yaml", encoding="utf-8"))
    dec = yaml.safe_load(open(base / "decisions.yaml", encoding="utf-8"))
    dec.sort(key=lambda x: x["date"])
    ev.sort(key=lambda x: x["date"])
    return meta, ev, dec

def ym(s):  # "1776-08" or "1755-1758" -> (year, month)
    m = re.match(r"(\d{4})(?:-(\d{2}))?", s)
    return int(m.group(1)), int(m.group(2) or 1)

def rel_time(date, cutoff):
    """Months since cutoff T, so prompts carry no calendar year."""
    y, m = ym(date); cy, cm = ym(cutoff)
    return (y - cy) * 12 + (m - cm)

def public_view(dec, seed):
    """Decision without the answer key, options shuffled and relabeled.
    Returns (view, mapping new_label -> original_label)."""
    rng = random.Random(f"{seed}:{dec['id']}")
    orig = sorted(dec["options"])
    perm = orig[:]; rng.shuffle(perm)
    labels = [chr(65 + i) for i in range(len(perm))]
    view = {"id": dec["id"], "situation": dec["situation"],
            "options": {lab: dec["options"][o] for lab, o in zip(labels, perm)}}
    return view, dict(zip(labels, perm))

# Real-world tokens that must never reach a predictor. Extend per figure in meta.yaml (banned:).
BASE_BANNED = ["washington", "america", "american", "british", "britain", "england", "english",
               "france", "french", "virginia", "congress", "continental", "hessian", "delaware",
               "yorktown", "trenton", "george", "president", "redcoat", "loyalist", "tory",
               "1775", "1776", "1781", "1783", "1789", "1793", "1796"]

def leak_lint(text, extra=()):
    low = text.lower()
    hits = [w for w in list(BASE_BANNED) + [e.lower() for e in extra]
            if re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", low)]
    return hits

def assert_clean(text, extra=()):
    hits = leak_lint(text, extra)
    if hits:
        raise ValueError(f"identity leak in prompt: {hits}")
    return text

def dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
