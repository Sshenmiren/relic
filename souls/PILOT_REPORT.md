# Pilot 1: one figure, 15 decisions, L2 anonymization (2026-12-11)

Schema v0.1 (20 dims, 0..100). Figure A (an 18th-century founding leader), cutoff T = start of the war, 15 evidence cards
before T, 15 decisions after T. Predictor/coder/builder: Claude Sonnet, isolated agents,
one batch per condition (items in a batch can see each other, so leak numbers are an upper bound).

| condition | log loss | top-1 acc |
|---|---|---|
| uniform (4 options) | 1.386 | 25% |
| bare (no soul, no memory) | **0.260** | **100%** |
| memory only | 0.494 | 100% |
| soul only | 0.566 | 100% |
| soul + memory | 0.675 | 100% |
| inverted soul | 0.916 | 73% |
| numeric, static prior | 2.298 | 27% |
| numeric, prequential loop (β=10) | 2.275 | 27% |
| numeric, loop, inverted prior | 3.520 | 7% |

Leak probe: identity guessed in top 3 on **15/15** items, real choice recalled on **15/15**.

## What this means

1. **L2 anonymization does not hide a famous figure.** The model recognizes every scene and
   simply recalls the answer. 100% accuracy for `bare` is memory, not inference.
2. Adding the soul or memory **lowers** accuracy: it pulls the model away from recall toward
   the profile. Even an inverted soul still gets 73%: recall outweighs the soul.
3. The honest pre-T soul disagrees with the famous later person. Built only from evidence
   before T (young officer: chases rank, resigns over demotion, sharp land deals), the prior
   scored power_drive 68/100, self_interest 72/100. The later decisions to refuse pay and give up power
   went the other way, so the numeric model did worse than uniform.
4. The loop moves θ in the right direction (self_interest 72 → 39, institutionalism 55 → 90,
   risk_loss 55 → 79) but β = 10 is far too confident for 15 noisy items. In-sample tuning
   picks β = 2 and α = 1 (log loss 0.37), which just leans on the recalled LLM prior; that
   number is not a valid result.

## Next

* Run L3 (domain transposition) + per-item isolated leak probe on DeepSeek; keep only items
  the probe fails to recognize.
* Add L4: decisions after the predictor model's training cutoff (cleanest test available).
* More figures (dev/test split by figure) before trusting any tuned β.
* Translation-stability test (§5) before any optimization through the role-play channel.
