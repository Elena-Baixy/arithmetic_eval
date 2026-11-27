# MechEvalAgent rerun, 2026-11-27 (arithmetic)

One pass of the MechEvalAgent evaluation pipeline (arXiv 2602.18458, `ChicagoHAI/MechEvalAgent`,
commit 5362468, `prompts/template_human`) on this repository. The evaluation outputs are in the
parent `evaluation/` folder; this folder holds what is needed to see how they were produced.

- `prompts/`: the filled prompts given to each agent. The only text change from the templates is the
  model cache path (`/net/projects2/...` replaced by `/net/spaces/chenhao/chai-lab/shared_models`).
- `notebooks/`: the Scribe session notebooks the agents wrote while working, including those of
  attempts that were cut short.
- `driver/`: the Slurm scripts used (one job per agent) and the job IDs.
- `token_usage.json`: token usage per agent.

Agents ran as `scribe claude --dangerously-skip-permissions -p` with Claude Code 2.1.326, model
`claude-fable-5-2`, Scribe as the only MCP server and user-level settings not loaded. The paper
repeats each evaluation three times; this is a single pass.

## Token usage

Total input = uncached input + cache writes + cache reads. Cost is Claude Code's own list-price
estimate. "Aborted attempts" are runs killed by a cluster node failure (j002-ds, 19:40 UTC) before
they wrote any result; they were rerun from scratch. Their input count is exact, their output count
is an undercount (the partial logs only record output tokens at the start of each message).

| repo | agent | status | turns | min | uncached input | cache write | cache read | total input | output | list-price $ | aborted attempts: n / input / output |
|---|---|---|---|---|---|---|---|---|---|---|---|
| arithmetic | code_evaluation | success | 38 | 11.1 | 74 | 81,469 | 2,184,940 | 2,266,483 | 26,876 | 2.82 | 1 / 362,984 / 166 |
| arithmetic | consistency_evaluation | success | 18 | 5.3 | 28 | 110,881 | 935,730 | 1,046,639 | 30,389 | 3.18 | 0 / 0 / 0 |
| arithmetic | generalization_test | success | 40 | 10.0 | 56 | 75,417 | 1,637,728 | 1,713,201 | 31,631 | 2.8 | 0 / 0 / 0 |
| arithmetic | replicator_model | success | 33 | 9.6 | 48 | 91,567 | 1,533,464 | 1,625,079 | 31,717 | 3.04 | 0 / 0 / 0 |
| arithmetic | replicator_evaluator | success | 17 | 2.4 | 26 | 46,093 | 493,884 | 540,003 | 10,062 | 1.24 | 0 / 0 / 0 |
| **arithmetic** | **total (5/5 agents)** | | | | 232 | 405,427 | 6,785,746 | 7,191,405 | 130,675 | 13.08 | 362,984 / 166 |
