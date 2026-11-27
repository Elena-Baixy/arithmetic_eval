# Replication evaluation — Vector Arithmetic in Concept and Token Subspaces

## Reflection

The repo has a `plan.md`, a short `CodeWalkthrough.md` (a README), three scripts and a plotting notebook. I reimplemented the lens construction, word embedding, nearest-neighbour test and rank truncation with plain `transformers` and forward hooks, vectorised over analogies, and compared against the cached JSON results the repo ships.

**Outcome.** 2,952 layer-sweep cells (41 tasks × 2 prefix conditions × 4 settings × 9 layers) match the cache with max abs. difference 9.5e-4. Of 1,728 rank-sweep cells, 1,721 match within 0.0023. The other 7 trace to NaN-corrupted cached files, not to a logic difference.

**What had to come from the code rather than the plan / walkthrough.** The plan describes the method at a high level. These details are only in the scripts:
- the layer grid (0,4,…,28,31) and that "layer ℓ" means the block output before the final norm;
- the exact prefix string per task;
- the candidate set (every word in the task file, operands not excluded) and which element is the target (`a − b + b'` → `a'`);
- which head-score file defines "top-k" (`*_copying_len30_n1024.json`, sorted by `score`);
- which layer each rank sweep uses.

None of these required guessing once the scripts were read.

**Issues recorded.**

1. *5-shot ICL baseline has no code.* The plan's word2vec experiment compares against it; the repo ships only `cache/skylines/*.json`. Not replicated.
2. *Rank-sweep script is not in the state that produced the cache.* `parallelogram_ranks.py` loops only over `['all']` (`# TODO uncomment`), yet concept and token rank files exist in the cache. `parallelogram_ranks.sh` has a truncated line (`--with_prefix --`). I ran the sweep for all three lenses.
3. *Seven cached rank-8 files contain only NaN scores* (`gram2-opposite`, `capitalize-last-letter`; token/all lenses). Their cached `nn_acc` (0.0 / 0.0345) is an artefact. I could not determine what produced the NaNs in the original run; my pipeline yields finite values (0.03–0.15) with three SVD backends. These cells are not in the paper's figures.
4. *Plan numbers vs. stored results.* The plan's "~" values differ from the cache (and from my replication) by up to 0.20: past-tense token ~0.65 vs 0.854; family concept ~0.60 vs 0.516; capitals raw ~0.47 is the layer-16 peak, the layer-20 value is 0.393. Orderings are unaffected.
5. *Plan wording broader than the data.* The token lens is best on 4 of 9 grammatical tasks, the concept lens on 4, and one is at chance. "Maintained down to r=256" holds for the task-appropriate lens only.
6. *Dead code path.* The different-left/right-prefix branch of `get_neighbors` calls `proj_onto_ov` with the wrong arguments and would fail; it is unused in the paper and I did not need it.
7. *No uncertainty reporting* in the original; none added here beyond the cell-by-cell comparison.
8. *My own error.* My first extraction used HF `hidden_states[-1]` for layer 31, which is post-norm. All 56 layer-31 cells were wrong (up to 0.064) until fixed with hooks. This is a replication pitfall, not a repo defect; the failed run remains in the notebook.

## Replication Evaluation — Binary Checklist

### RP1. Implementation Reconstructability — **PASS**

All lens experiments (four settings, layer sweep, rank sweep, with and without prefixes) were reconstructed from the plan plus the scripts and reproduce the stored results. The operational details missing from the plan and walkthrough are unambiguous in the code. This is a qualified pass: the 5-shot ICL baseline cannot be reconstructed at all (no code), and the shipped rank-sweep script has the concept/token loop disabled. I judged these as gaps around the core experiment rather than major guesswork within it; a stricter reading that counts the ICL baseline as a required component would give FAIL.

### RP2. Environment Reproducibility — **PASS**

The provided environment (torch 2.8.0, transformers 4.57.6, nnsight 0.8.4) loaded Llama-2-7b-hf from the local model cache without changes. All data and head-score files are in the repo. No external API was needed. The repo has no requirements file, but nothing beyond torch/transformers/matplotlib is required for the method.

### RP3. Determinism and Stability — **PASS**

The pipeline has no sampling. Re-running embeddings and lens construction gave bit-identical tensors and identical accuracies. Agreement with the original authors' cached results (different library, different hardware) is within one analogy on the layer sweep. The only instability observed is in truncated-SVD results, where 153 of 1,721 cells differ from the cache by a few analogies (max 0.0023).

### RP4. Demo Presentation — **NA**

The repo is not demo-only; the full experiments were replicated from the scripts.

## Special cases

- `cache/skylines/*.json` (5-shot ICL baseline): no generating code; not replicated, read from cache for figure reference lines only.
- `cache/causal_scores/Llama-2-7b-hf/*.json`: head rankings from prior work, used as given.
- No external API or proprietary service was required.

## Summary

The stored results of this repository replicate: an independent implementation matches 2,952/2,952 layer-sweep cells (max difference 9.5e-4) and 1,721/1,728 rank-sweep cells (max 0.0023), with the 7 exceptions explained by NaN-corrupted cache files. The qualitative conclusions hold. The main gaps are the missing ICL-baseline code, a rank-sweep script left in a partially disabled state, and plan numbers that are looser than the actual results. Checklist: RP1 PASS (qualified), RP2 PASS, RP3 PASS, RP4 NA.
