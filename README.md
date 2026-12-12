<h1 align="center">R E L I C</h1>
<p align="center"><b><i>Distill your soul.</i></b></p>

<p align="center">
<img alt="python" src="https://img.shields.io/badge/python-3.11%2B-0b0f19?style=flat-square&labelColor=0b0f19&color=00f0ff">
<img alt="tests" src="https://img.shields.io/badge/tests-53%20passing-0b0f19?style=flat-square&labelColor=0b0f19&color=fcee0a">
<img alt="leakage" src="https://img.shields.io/badge/future%20leakage-0-0b0f19?style=flat-square&labelColor=0b0f19&color=ff003c">
<img alt="data" src="https://img.shields.io/badge/data%20shipped-none-0b0f19?style=flat-square&labelColor=0b0f19&color=00f0ff">
</p>

---

Most "digital twin" projects clone how a person **talks**. RELIC models how a person **decides**.

Feed it a chat history. It reconstructs who the other person is, what happened between you and when, and how they tend to choose when something happens to them: reply or go quiet, lean in or deflect, accept or push back. Then it freezes time at any moment **T**, predicts their next move from only what was knowable before T, and grades itself against what they actually did.

The voice is a side effect. The target is the choice.

## The pipeline

```mermaid
flowchart LR
    A[(chat exports<br/>WeChat · Instagram)] --> P0
    U[/user testimony/] --> P1
    subgraph P0 [0 · PROFILE]
      direction TB
      a1[claim extraction] --> a2[verbatim quote check] --> a3[4 independent verifiers] --> a4[calibrated confidence]
    end
    subgraph P1 [1 · TIMELINE]
      direction TB
      b1[multi-platform merge] --> b2[per-person time zones + inferred sleep] --> b3[events with provenance + known_at]
    end
    subgraph P2 [2 · FIT THE SOUL]
      direction TB
      c1[initial personality model] --> c2[predict reaction to event at T] --> c3[compare with real reaction] --> c4[revise behavior rules] --> c2
    end
    subgraph P3 [3 · BACKTEST]
      direction TB
      d1[time-split train / val / test] --> d2[paired bootstrap gate] --> d3[test set touched once]
    end
    P0 --> P2
    P1 --> P2
    P2 <--> P3
```

### 0 · Profile: who are they?
LLM workers extract observable claims about the person ("goes quiet after being pushed", "replies in under 2 min when the topic is hers"). Every claim must cite message ids and an exact quote, which a script checks **verbatim**. Four independent verifiers then attack each claim for overreach, sarcasm and misreading. Anything contested is demoted. Confidence is calibrated against human grading, and self-descriptions (questionnaires) are cross-checked against behavior. **When what they say about themselves disagrees with what they do, behavior wins.**

### 1 · Timeline: what happened, and when could anyone know it?
Chats from several apps merge into one timeline with per-person time zones (including relocations), sleep windows inferred from activity, interjection-aware turn merging, and a hard split between real silence and export gaps. Events that never made it into the chat come from **user testimony**. They are tagged `user_recollection` with their own confidence, and never treated as evidence. Every fact carries `known_at`: the earliest moment it could have been known.

### 2 · Fit the soul: what will they choose?
Start from the profile. Cut the timeline at T, hand an isolated predictor only the past, and ask: *the user just sent this. Will they reply? How fast? Warm, cold, deflecting, bargaining?* Compare with what actually happened, then revise a small set of **behavior rules** from the errors, under strict anti-overfitting limits:
- at most 3 edits per round, 15 rules total, 80 characters each
- every rule needs 3 or more pieces of evidence from 2 or more different days
- every rule carries `learned_until` and is invisible to any cutoff before it
- scoring is **behavior-only**: reply or not, reaction tier, stance, effort. Wording is ignored, and items that depend on off-chat context are excluded.

Reply timing is not an LLM guess at all. It is a **censored, weighted Kaplan-Meier** model on awake time, with hot/warm/cold contexts shrunk hierarchically, then mapped back to wall-clock time through the person's own sleep pattern.

### 3 · Backtest: prove it, or throw it away
- **Time freezing is enforced, not promised.** `assert_point_in_time` refuses to build a prompt if any message, claim or rule from after T slips in, or if any project-revealing word does.
- Chronological 60/20/20 split. The optimizer only sees train.
- A change is accepted only if P(improve) ≥ 0.9 **and** the gain is at least 2× the measured noise SE.
- Sycophancy is measured directly: does the model predict a warmer response than reality?
- Blind judges try to pick the real reply out of a lineup.

## What the backtests said

Results on a synthetic dataset (~18k messages, 800 claims). Behavior score 0 to 3, validation set, 69 items × 3 samples.

| Predictor setup | Behavior score |
|---|---|
| Full profile + 200 recent messages | **2.02** |
| Static personality portrait + 40 messages | 1.87 |
| Knowledge base, no portrait | 1.81 |
| Stranger (no knowledge at all) | 1.68 |

Knowing who someone is measurably beats guessing (+0.34 over a stranger). The negative results stayed in. These all **lost** to the simple setup: multi-turn roleplay, longer contexts (up to 12k messages), weekly-rewritten portraits, and a frontier-model "psychologist" write-up. The noise floor (SE ≈ 0.10) was measured before any claim of improvement.

## Repository

| | |
|---|---|
| `core/` | stage 1: ingest, timeline, time zones, sleep, silence |
| `kb/` | stage 0: claims, verification, calibration, `as_of(T)` snapshots |
| `backtest/` | stages 2 and 3: latency model, isolated packer, fit loop, judges, scoring. `experiments/` holds every run's script. |
| `sandbox/` | interactive lab: pick T, play your side, watch the predicted reaction. Local web UI, Windows exe. |

```bash
pip install -r requirements.txt pytest
cd core && python -m pytest -q tests && python scripts/m0.py examples/synthetic
```

Windows: grab `RELIC-Sandbox-win64.zip` from **Releases**, then drop your own `data/` and `keys.env` next to the exe. Backends: DeepSeek, Claude, or any OpenAI-compatible API.

> **Bring your own ghosts.** No chat logs, databases, claims or keys ship with this repo. All of them are git-ignored by design.
