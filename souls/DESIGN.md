# Souls: can an 18-number personality predict a historical decision?

Sub-project of RELIC. RELIC freezes time at T, gives an isolated model only what was knowable
before T, and grades the predicted **choice** against what really happened. Souls applies the
same loop to public figures, with one change: the personality is a vector of numbers, not a
paragraph of text.

```
historical record ──► evidence cards (known_at < T) ──► soul prior θ0 (18 traits in [-1,1], mean + sd)
                                                         │
decision k (anonymized situation + shuffled options) ────┤
        │                                                ▼
        └──► blind option coder ──► option positions x_k, relevance r_k
                                                         │
                        predict P(option | θ, x_k, r_k) ─┤──► score vs history
                        observe real choice ─► update θ ─┘   (then decision k+1)
```

## 1. Soul schema (`schema/soul_dims.yaml`, v0.2)

18 broad bipolar traits, each in [-1, +1]; the name is the +1 pole, 0 means no lean.
A soul reads like `Ambition +0.7, Calm +0.3, Confidence -0.5`.

| group | traits |
|---|---|
| drive | ambition 进取, confidence 自信, risk 冒险, decisive 果断, farsight 远见 |
| social | extravert 外向, control 独断, loyalty 忠诚, trust 信任, populist 从众, face 好名 |
| conduct | rules 守规, pragmatic 务实, selfish 利己, keepword 守诺 |
| temper | calm 冷静, harsh 严厉, hardline 强硬 |

Rules for a trait:
* Coarse on purpose: one word each, so a person cannot be over-fitted with narrow,
  situation-specific dimensions.
* It must show up in a **choice**, not in tone: each pole is written as a behavior
  (`low:` / `high:`) and has a `probe:` (the kind of decision that reveals it).
* A trait that never separates options across figures (coder relevance ≈ 0) gets cut;
  two traits whose posteriors always move together get merged. That is the only way the
  schema changes (§5).

v0.1 (20 narrower dims on 0..100, `schema/soul_dims_v0.1.yaml`) was used for pilot 1 and is
kept so that run stays reproducible (`--schema schema/soul_dims_v0.1.yaml`).

## 2. Data per figure (`figures/<name>/`)

| file | content | who sees it |
|---|---|---|
| `evidence.yaml` | behavior-only cards dated before cutoff T | soul builder, `mem` predictor |
| `decisions.yaml` | dated decisions after T: anonymized situation, 4 options, `real` | predictor sees situation + shuffled options only |
| `meta.yaml` | real identity, sources, alias map | nobody but the scorer |

A decision only enters the set if (a) the options were really open at the time and (b) a
source documents the choice. Situations contain only what the person knew then.

## 3. Anonymization levels

| level | what changes | example |
|---|---|---|
| L1 | titles generalized | "US president" → "head of a democracy" |
| L2 | all names fictional, structure real (pilot) | Britain → "Empire of Varr" |
| L3 | domain transposed, structure kept | a rebel army's winter crossing → a start-up betting its last cash on a rival's weak quarter |
| L4 | post-cutoff decisions | events after the predictor model's training cutoff |

`data.assert_clean` refuses any prompt containing real names, places, or years.
Dates in prompts are relative ("14 months after your memories end").

## 4. Leak control (the main risk)

An LLM has read every biography. A correct prediction can be **recall**, not inference.
Every run therefore includes:

1. **Identity probe**: per decision, the model is asked who it is, which event, which year,
   and which option was chosen. Items it recognizes are reported separately.
2. **Bare baseline**: no soul, no memory. If bare is already right, the soul has nothing to add.
3. **Wrong soul**: inverted soul (100 − θ) and, with more figures, a soul swapped from another
   person. If accuracy barely moves, the soul is not driving the choice.
4. **Numeric channel**: the ideal-point model in §5 never sees the situation text after coding,
   so it cannot recall history. Its only path to the answer is θ.
5. **Clean sets**: L3 transposition, obscure decisions, and L4 post-cutoff decisions. Only these
   count as evidence that the soul model infers anything.

## 5. The self-improving loop (numeric, not text)

RELIC showed that letting an LLM rewrite a text portrait from its errors overfits and loses.
Here the thing being tuned is an 18-number vector with a probability model on top.

**Choice model** (ideal point / multinomial logit):

    U_k = −β · Σ_d r_d (θ_d − x_kd)²  +  α · log q_k        P(k) = softmax(U)

* `x_kd`: where option k sits on dimension d, coded once by a blind LLM coder that sees the
  situation and options but not the person or the answer.
* `r_d`: how much dimension d separates the options in this decision (0..3 → 0..1).
* `q_k`: optional LLM role-play prior without a soul; α = 0 turns it off.

Internally every trait is mapped to [0,1] ((v+1)/2).

**Belief over θ** is a particle cloud (4000 particles) starting from the builder's prior
N(μ0, σ0), with σ0 wide where the builder had little evidence.

**Prequential loop**: for each decision in time order: predict → score → observe the real
choice → Bayesian update (importance weights, resample + jitter when ESS < 50%). Every score
is made with a belief built only from the past, so there is no lookahead inside a figure.
`tests/test_prequential_has_no_lookahead` enforces this.

**Why this cannot just memorize**

* 18 traits vs ~15 decisions per person: the posterior is anchored by the literature prior
  (σ0) and each update is a bounded Bayesian step, not a free refit.
* Later decisions are always the holdout for earlier ones (time order).
* Hyperparameters (β, prior strength, α, jitter) are tuned on **dev figures** and frozen;
  **test figures** are scored once. Gate for adopting a change: paired bootstrap
  P(improve) ≥ 0.9 and gain ≥ 2 × noise SE (same gate as RELIC).
* Across figures, dimension weights and the coder's per-dimension calibration can be pooled
  hierarchically; that is the only place the schema itself learns.

**Translation stability (run before any optimization).** The LLM role-play channel turns θ
into a choice. Before tuning θ through it, measure (a) repeat runs at fixed θ (same prompt,
temperature > 0, ≥ 5 samples): spread of P(option); (b) small θ perturbations (±10 on one
dim): does the choice move in the direction the coder predicts? If (a) is noisier than the
effect of (b), optimizing θ through role-play is fitting noise; use the numeric channel.

## 6. Scoring

Per decision: probability of the real option. Report log loss, top-1 accuracy, Brier, all
against uniform, bare, inverted soul, flat prior. Wording is never scored.

## 7. Running

```
cd souls
python -m soulbt.run prepare --fig washington --out OUT --stage 1   # builder, coder, leak, bare, mem
#   answer OUT/prompts/<task>.txt with isolated agents, or: python -m soulbt.run call --out OUT --task <task>  (DeepSeek, env DEEPSEEK_API_KEY)
python -m soulbt.run prepare --fig washington --out OUT --stage 2   # soul, inv_soul, soul_mem (needs builder answer)
python -m soulbt.run score --fig washington --out OUT
python -m pytest tests
```
