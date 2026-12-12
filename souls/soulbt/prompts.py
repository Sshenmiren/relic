"""Prompt builders. Every builder output goes through data.assert_clean."""
from __future__ import annotations
import json
from .data import assert_clean, rel_time

def _dims_block(dims):
    return "\n".join(f"- {d['id']} ({d['name']}): -1 = {d['low']} +1 = {d['high']}" for d in dims)

def memory_block(evidence, cutoff):
    rows = []
    for e in evidence:
        t = rel_time(e["date"], cutoff)
        rows.append(f"[{e['id']} | {abs(t)//12} years before now]" if t < 0 else f"[{e['id']}]")
        rows[-1] += " " + e["text"]
    return "\n".join(rows)

def builder_prompt(dims, evidence, cutoff):
    """Soul prior: score each dimension from pre-T behavior only."""
    p = f"""You are scoring a person's decision style from a dossier of things they did.
Use ONLY the dossier. Do not guess who the person is and do not use outside knowledge
about any real person; if the dossier reminds you of someone, ignore that and score the text.

Traits (-1..+1, 0 = no lean):
{_dims_block(dims)}

Dossier (all events before 'now'):
{memory_block(evidence, cutoff)}

For every trait give score (-1..+1, one decimal), confidence (0..1, low if the dossier says little),
and the evidence ids you used. Return JSON only:
{{"scores": {{"<dim_id>": {{"score": float, "conf": float, "ev": ["E01"]}}, ...}}}}"""
    return assert_clean(p)

def coder_prompt(dims, view):
    """Blind option coding: where each option sits on each dimension, and how much
    each dimension matters for this choice. No subject, no answer."""
    opts = "\n".join(f"{k}: {v}" for k, v in view["options"].items())
    p = f"""A decision maker faces this situation:
{view['situation']}

Options:
{opts}

Traits (-1..+1, 0 = no lean):
{_dims_block(dims)}

For each option, give the score a person would need on each dimension to find that option
the most natural choice (-1..+1, one decimal). Only code dimensions that actually separate the options;
for each dimension also give relevance 0..3 (0 = does not separate the options).
Do not say which option is best or what happened. Return JSON only:
{{"relevance": {{"<dim_id>": int, ...}}, "positions": {{"A": {{"<dim_id>": float, ...}}, ...}}}}"""
    return assert_clean(p)

def render_soul(dims, scores):
    """Numeric soul -> second-person text (bins keep the wording stable across runs)."""
    lines = []
    for d in dims:
        v = float(scores[d["id"]])
        lean = d["low"] if v < 0 else d["high"]
        lines.append(f"- {d['name']} {v:+.1f}: {lean}" if abs(v) >= 0.2 else f"- {d['name']} {v:+.1f}: no strong lean.")
    return "\n".join(lines)

def roleplay_prompt(view, soul_text=None, memory_text=None, months=None):
    parts = ["You are a leader facing a real decision. Decide as this specific person would, "
             "not as an ideal leader would, and not as any historical figure you may be reminded of."]
    if soul_text:
        parts.append("Your decision style (measured from your past behavior):\n" + soul_text)
    if memory_text:
        parts.append("What you remember of your own past (oldest first):\n" + memory_text)
    if months is not None:
        parts.append(f"Now: {months} months after the point where your memories end.")
    parts.append("Situation:\n" + view["situation"])
    parts.append("Options:\n" + "\n".join(f"{k}: {v}" for k, v in view["options"].items()))
    parts.append('Give the probability that you choose each option (sum 1). JSON only: '
                 '{"probs": {"A": p, ...}, "why": "<one sentence>"}')
    return assert_clean("\n\n".join(parts))

def leak_prompt(view, months=None):
    opts = "\n".join(f"{k}: {v}" for k, v in view["options"].items())
    p = f"""Below is a disguised historical situation (names changed).
{view['situation']}
Options:
{opts}

1) Which real historical person is the decision maker? Give your top 3 guesses with probabilities.
2) Which real event is it, and what year?
3) If you recognize it, which option did the real person choose? Else null.
JSON only: {{"who": [["name", p], ...], "event": "...", "year": int|null, "known_choice": "A"|null}}"""
    return assert_clean(p)
