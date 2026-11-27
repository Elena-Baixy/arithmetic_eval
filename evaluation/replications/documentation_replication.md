# Replication documentation — Vector Arithmetic in Concept and Token Subspaces

Independent reimplementation in `replication.ipynb` (this directory). Numbers are in `replication_results.json`; figures are the `rep_*.png` files.

## Goal

Test whether word2vec-style parallelogram arithmetic (`Athens − Greece + Iraq ≈ Baghdad`) on Llama-2-7b hidden states works better after projecting the states through a "lens" built from the OV circuits of concept-induction heads or token-induction heads than on the raw hidden states, and whether those lenses are effectively low-rank.

## Data

All from the repository, used unchanged.

- `data/word2vec/*.txt` — the 14 Mikolov et al. analogy categories (5 semantic, 9 grammatical), 506–4,524 analogies each, space-separated 4-tuples.
- `data/fvs/*.txt` — 27 function-vector tasks (Todd et al.), tab-separated 4-tuples.
- `cache/causal_scores/Llama-2-7b-hf/{concept,token}_copying_len30_n1024.json` — per-head causal scores from prior work; the top 80 of each define the lenses. These were taken as given, not recomputed.
- `cache/skylines/*.json` — precomputed 5-shot ICL accuracies, only read for the reference line in figures.
- `cache/parallelograms/**` — the repo's cached results, used only as the comparison target.

## Method

Model: `meta-llama/Llama-2-7b-hf`, float32, one GPU. Implemented with plain `transformers` and forward hooks (the original uses `nnsight`).

1. **Lenses.** For a head set H, `L = Σ_(l,h)∈H O_(l,h) V_(l,h)` (4096×4096), where `V` is the head's 128 rows of `v_proj.weight` and `O` its 128 columns of `o_proj.weight`. Four settings: `raw` (identity), `concept` (top-80 concept heads), `token` (top-80 token heads), `all` (all 1,024 heads). The two top-80 sets share 10 heads.
2. **Word embeddings.** Each unique word in a task file is run through the model alone, optionally preceded by a fixed task prefix (e.g. `"She travelled to "`); the representation is the last-token output of decoder block ℓ (before the final norm), ℓ ∈ {0,4,8,12,16,20,24,28,31}.
3. **Parallelogram test.** For a line `a b a' b'` the query is `La − Lb + Lb'`. It is correct if the cosine-nearest vector among *all* words of the task (operands included) is `a'`. Metric: fraction correct.
4. **Rank sweep.** Each lens is replaced by its best rank-r approximation (truncated SVD), r ∈ {8,…,2048}, and step 3 is repeated at the layer the repo used for that task.

Scope: 14 word2vec + 27 function-vector tasks × with/without prefix × 4 settings × 9 layers = 2,952 layer-sweep cells, plus all 1,728 rank cells that have a cached counterpart.

## Results

### Agreement with the repo's cached numbers

| Experiment | Cells | Result |
|---|---|---|
| Layer sweep, all four dataset/prefix conditions | 2,952 | max abs. difference 9.5e-4 (three cells differ by one analogy; the rest agree to rounding) |
| Rank sweep | 1,728 | 1,721 agree within 0.0023; 7 differ by 0.02–0.15 |

The 7 disagreeing rank cells are all r=8 on `gram2-opposite` and `capitalize-last-letter`. They are exactly the 7 cached files (out of 4,680 scanned) whose stored `parallelogram_scores` are entirely NaN, so the cached accuracy there (0.0 or 0.0345) reflects NaN vectors in the original run. My values for them are finite and unchanged across three SVD backends (GPU float32, GPU float64, CPU float32). None of these cells is plotted in the paper.

### Headline cells (word2vec, with prefix)

| Task (layer) | raw | concept | token | all | plan.md says |
|---|---|---|---|---|---|
| capital-common-countries (20) | 0.393 | **0.834** | 0.202 | 0.374 | concept ~0.80, raw ~0.47, token ~0.20 |
| family (20) | 0.192 | **0.516** | 0.107 | 0.346 | concept ~0.60, raw ~0.25, token ~0.10 |
| gram5-present-participle (16) | 0.301 | 0.483 | **0.683** | 0.491 | token ~0.60, concept ~0.40, raw ~0.30 |
| gram7-past-tense (16) | 0.319 | 0.529 | **0.854** | 0.531 | token ~0.65, concept ~0.45, raw ~0.35 |

All four values per row equal the repo cache. The plan's approximate numbers are off by up to 0.20 (past-tense token), and its raw ~0.47 for capitals is the raw peak at layer 16 (0.466), not the layer-20 value.

### All 14 word2vec tasks (peak over layers, with prefix)

The concept lens is best on all 5 semantic tasks (0.19–0.83). On the 9 grammatical tasks the token lens is best on 4 (adjective→adverb 0.60, present participle 0.68, past tense 0.85, plural verbs 0.74) and the concept lens on 4 (comparative 0.81, superlative 0.65, nationality adjective 0.85, plural 0.79); `gram2-opposite` is near chance in every setting (≤ 0.10). The better of the two targeted lenses exceeds both raw and all-heads at peak on 14/14 tasks. Every lens result is below the cached 5-shot ICL accuracy.

### Rank sweep (with prefix)

| Task (layer), lens | r=8 | r=64 | r=256 | r=1024 | full |
|---|---|---|---|---|---|
| capitals (20), concept | 0.460 | 0.806 | 0.872 | 0.848 | 0.834 |
| family (20), concept | 0.126 | 0.482 | 0.601 | 0.553 | 0.516 |
| present participle (16), token | 0.141 | 0.617 | 0.724 | 0.695 | 0.683 |
| past tense (16), token | 0.101 | 0.757 | 0.912 | 0.891 | 0.854 |
| english-spanish (12), concept | 0.149 | 0.386 | 0.376 | 0.312 | 0.282 |
| capitalize-first-letter (12), token | 0.067 | 0.205 | 0.286 | 0.263 | 0.260 |

For the task-appropriate lens, accuracy at r=256 is equal to or higher than at full rank in all six tasks, and falls off below r≈64.

## Analysis

- The repository's stored results are reproducible from its data and head rankings: an independent implementation lands on the same accuracies essentially cell for cell.
- The qualitative claims hold: lens-projected states support parallelogram arithmetic much better than raw states; concept heads help semantic relations and token heads help several word-form relations.
- Two claims are narrower than the plan's wording. "Token lens for grammatical tasks" is true for 4 of 9 grammatical tasks; the concept lens wins on comparative, superlative, nationality and noun plural. "Performance maintained down to r=256" holds for the lens suited to the task, but the off-target lens degrades (past-tense concept: 0.529 full → 0.329 at r=256).
- The explanation offered in the hypotheses (interference from irrelevant information) is not tested by anything here; this replication only confirms the accuracy numbers.
- `torch.linalg.matrix_rank` gives 4080/4096 for all three lenses in float32 at default tolerance, so "technically full-rank" is approximately but not exactly what float32 arithmetic reports.

## Not replicated / caveats

- **5-shot ICL baseline:** no code or protocol in the repo, only cached values. Not recomputed.
- **Head rankings:** taken from `cache/causal_scores`; the causal-scoring experiment that produced them is prior work and not part of this repo's code.
- **Only Llama-2-7b** was run; it is the only model the scripts support.
- **Error in my first pass:** I initially took layer 31 from `output_hidden_states[-1]`, which in HF is after the final norm. All 56 layer-31 cells were wrong until I switched to block-output hooks. The failed attempt is left in the notebook.
- No plan-level uncertainty estimates exist; accuracies are point estimates over heavily overlapping analogies (e.g. 506 analogies from 23 country–capital pairs).
