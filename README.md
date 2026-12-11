<h1 align="center">R E L I C</h1>
<p align="center"><b><i>Distill your soul.</i></b></p>
<p align="center"><code>chat logs ▸ timeline ▸ knowledge base ▸ a ghost that answers like them</code></p>

---

Freeze time at any moment **T**. RELIC rebuilds a person from everything they said *before* T: habits, rhythms, tells. Then it predicts whether they reply, when, and what they say. After that it checks itself against what actually happened.

No peeking into the future. No flattery. Every prediction gets scored.

## Highlights

- **Point-in-time isolation.** Every claim carries `known_at`; the packer hard-fails on any message or fact from after T.
- **Quote-verified knowledge base.** LLM-extracted claims are checked verbatim against the source, cross-examined by independent verifiers (overreach / sarcasm / misread), and calibrated on human grades.
- **Statistical reply-time model.** Censored, weighted Kaplan–Meier on awake time, per-person time zones and inferred sleep. No LLM guessing for "will they reply".
- **Honest backtests.** Time-split train/val/test, paired bootstrap gates, blind judges, sycophancy-bias metrics.
- **Local sandbox.** Browser UI on 127.0.0.1. Continue a conversation from T and watch predictions. DeepSeek, Claude, or any OpenAI-compatible backend. Ships as a Windows exe.

## Layout

| | |
|---|---|
| `core/` | import WeChat / Instagram exports, build timeline |
| `kb/` | claim extraction, verification, calibration, `as_of(T)` |
| `backtest/` | latency model, packer, predict / judge / score, fitting loop |
| `sandbox/` | interactive local web app + exe build |

## Run

```bash
pip install -r requirements.txt pytest
cd core && python -m pytest -q tests
```

Sandbox: put your own data in `sandbox/data/` (see its README), then `sandbox/start.bat`. Windows exe: grab `RELIC-Sandbox-win64.zip` from Releases (built by GitHub Actions on every sandbox change).

> **Bring your own ghosts.** No data ships with this repo. Chat logs, databases, claims and keys are git-ignored.
