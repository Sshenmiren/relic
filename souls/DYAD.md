# Souls on a private dyad (one real person, from chat logs)

Pilot 1 showed that famous figures are a recall test. A private person from a chat log is the
opposite: the model has never seen them, so any skill has to come from the soul and memory.
This file is the plan for that case. **No chat data, labels or soul values go in this repo**;
code reads them from a private data directory (`--data`).

## Decisions

A decision = one "the other side sends a turn → the target replies" pair from RELIC's
`build_items` (1,403 pairs in the current private set). Options are the fixed reaction classes
used across RELIC and dyad-strategy: `cold / deflect / alt / accept / warm` (none = no reply is
handled by RELIC's latency model, not here). Labels come from the existing shared label cache;
nothing is re-annotated.

Split by time as in RELIC: train 60% / val 20% / test 20%; test is scored once.

## Model

Same ideal-point logit as `soulbt.model`, plus per-class intercepts (the target accepts most
of the time; without intercepts the traits would have to explain the base rate):

    U_k = b_k − β Σ_d r_d (θ_d − x_kd)²

* `x_kd, r_d`: blind coder (DeepSeek) reads only the turn being replied to and the 10 messages
  before it, and places each reaction class on the 18 traits for this situation.
* `θ`: 18 traits in [−1, 1]. Prior from the target's own self-report questionnaire and
  verified KB claims known before the train window ends.
* Loop: prequential particle filter over train, with a small random-walk drift on θ
  (people change: fights, breakups, reconciliations). `b_k`, β, drift and prior strength are
  tuned on train → val; the gate is the RELIC one (paired bootstrap P ≥ .9, gain ≥ 2 SE).

## Comparisons (same items, 5-class log loss)

1. class base rate (train frequencies)
2. existing per-person ordinal model (dyad-strategy-h profile v3) where its items overlap
3. existing advisor backtest items (Opus + skill vs plain Opus) where they overlap
4. numeric soul loop (this)
5. LLM role-play on test: pack200 + static portrait (RELIC best) vs the same + rendered soul
   vs the same + inverted soul

## Before optimizing through role-play

Translation stability on 30 val items: 5 samples at fixed θ, then ±0.3 on one trait. If
repeat noise exceeds the shift, role-play cannot carry θ and only the numeric channel is tuned.

## Running (`soulbt/dyad.py`)

```
python -m soulbt.dyad code  --labels LABELS.jsonl --db CHAT.db --codes CODES.jsonl --limit 20   # smoke test first
python -m soulbt.dyad code  --labels LABELS.jsonl --db CHAT.db --codes CODES.jsonl              # all items, resumable
python -m soulbt.dyad prior --profile-src SELF_REPORT.md --claims CLAIMS.jsonl --labels LABELS.jsonl --out PRIOR.json
python -m soulbt.dyad fit   --labels LABELS.jsonl --codes CODES.jsonl --prior PRIOR.json --out FIT.json          # train -> val grid + gate
python -m soulbt.dyad fit   ... --test                                                                          # once, after the gate
```
Needs `DEEPSEEK_API_KEY`. The role-play comparison (step 5) and the stability test reuse
RELIC's `backtest` packer and are wired up after the numeric loop passes the gate.
