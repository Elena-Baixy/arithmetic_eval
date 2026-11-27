# Documentation Evaluation Summary — Vector Arithmetic in Concept and Token Subspaces

**Original documentation:** `documentation.pdf` (the paper; the repo has no `documentation.md`), with `plan.md` and the cached results in `cache/parallelograms` and `cache/skylines` as the numerical reference.
**Replicated documentation:** `evaluation/replications/documentation_replication.md`

The replicated numbers were re-checked here against the original cache and the replication's own `replication_results.json` and notebook outputs, not taken from the replicator's text alone.

## Results comparison

The replicated results match the original. All 2,952 layer-sweep cells in `replication_results.json` (14 word2vec + 27 function-vector tasks, with and without prefix, 4 settings, 9 layers) agree with the original cached accuracies to a maximum absolute difference of 9.5e-4 (maximum relative difference 0.6% on cells with accuracy above 0.05). The four headline tasks at the paper's layers are identical to three decimals:

| Task (layer) | raw | concept | token | all |
|---|---|---|---|---|
| capital-common-countries (20) | 0.393 | 0.834 | 0.202 | 0.374 |
| family (20) | 0.192 | 0.516 | 0.107 | 0.346 |
| gram5-present-participle (16) | 0.301 | 0.483 | 0.683 | 0.491 |
| gram7-past-tense (16) | 0.319 | 0.529 | 0.854 | 0.531 |

These agree with the curves in the paper's Figures 1–3 and with the only numbers the paper states in prose (concept 80% vs. raw 47% for capitals: replicated 0.834 at layer 20 and a raw peak of 0.466 at layer 16). The six-row rank-sweep table matches the original cache to within 0.001 in every cell. The 7 rank-8 cells the replication reports as disagreeing (0.02–0.15) are confirmed to be exactly the 7 original cache files whose `parallelogram_scores` are all NaN; none is plotted in the paper.

The replication correctly notes that the approximate values in `plan.md` are looser than the original's own stored results (e.g. past-tense token "~65%" vs. 0.854; family concept "~60%" vs. 0.516). That is a discrepancy inside the original materials, not a replication deviation: the replicated values equal the original cache and figures.

## Conclusions comparison

The conclusions are consistent with the original:

- Lens-projected states support parallelogram arithmetic much better than raw hidden states.
- The concept lens is best on semantic tasks; the token lens is best on word-form tasks (adjective→adverb, present participle, past tense, plural verbs).
- The `opposite` task is near chance in all settings.
- Lens accuracy does not exceed 5-shot ICL accuracy.
- Low-rank approximations (r = 256) preserve, or slightly improve, accuracy for the task-appropriate lens.

Two original claims are stated more narrowly, both supported by the original's own data and compatible with the paper's text:

- The token lens wins on 4 of 9 grammatical tasks. The paper itself says noun plurals work in both concept and token space.
- Rank-256 performance is maintained for the task-appropriate lens but not the off-target one (past-tense concept: 0.529 full rank, 0.329 at r = 256, confirmed in the original cache).

The replication states that the "interference" hypothesis is not directly tested; the original also presents it only as a hypothesis.

Minor differences that do not change the verdict:

- The replication reports the better targeted lens beating all-heads at peak on 14/14 word2vec tasks, while the paper's Figure 2 caption excepts gram1, gram3 and gram4. The original cache supports 14/14 at peak, with small margins on gram3 and gram4.
- The paper says capitals are "just as good as" 5-shot ICL; the replication says every lens result is below ICL (0.834 vs. 0.855). These are the same finding at different precision.
- The replication does not restate the appendix remarks on prefix vs. no-prefix differences or on why function-vector tasks fail, although it reproduces those numbers.

## External or hallucinated information

None found. Everything in the replicated documentation that is not in the paper comes from the repository's data or from the replication run itself, and was verified:

- 10 heads shared between the two top-80 sets, and `matrix_rank` = 4080/4096 in float32 (both in the notebook outputs);
- the 7 NaN-corrupted cache files (confirmed by scanning all 4,680 cache files);
- dataset sizes of 506–4,524 analogies and 23 country–capital pairs (data files and skyline cache);
- the replicator's own layer-31 extraction error (visible in the notebook, max difference 0.064).

The only citations (Mikolov et al., Todd et al.) are those of the original.

## Checklist

| Item | Criterion | Result |
|---|---|---|
| DE1 | Result Fidelity | **PASS** |
| DE2 | Conclusion Consistency | **PASS** |
| DE3 | No External or Hallucinated Information | **PASS** |

## Final verdict

**Pass**
