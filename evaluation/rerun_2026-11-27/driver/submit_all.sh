#!/bin/bash
# Stage 1: four evaluator agents per repo (one GPU job each). Stage 2: the
# replicator evaluator, which starts when that repo's replicator job has ended.
# general partition only (complementary-ai is down).
set -euo pipefail
R=/net/spaces/chenhao/chai-lab/smallyan/mechevalagent_rerun
cd $R
: > driver/jobs.tsv
for spec in "filter filter_eval gpu:2" "interpdetect InterpDetect_eval gpu:1" "arithmetic arithmetic_eval gpu:1"; do
  set -- $spec; TASK=$1; REPO=$2; GRES=$3
  for P in code_evaluation consistency_evaluation generalization_test replicator_model; do
    G=$GRES; MEM=64G
    # filter's model is Llama-3.3-70B (about 141 GB in fp16): two 80 GB GPUs for the agents that run it
    [ "$TASK" = filter ] && [ "$P" != consistency_evaluation ] && MEM=200G
    [ "$TASK" = filter ] && [ "$P" = consistency_evaluation ] && G=gpu:1
    J=$(sbatch --parsable --job-name=mea_${TASK}_${P} --gres=$G --constraint=a100 --mem=$MEM driver/run_agent.sbatch $TASK $REPO $P)
    echo -e "$TASK\t$P\t$J" | tee -a driver/jobs.tsv
    [ "$P" = replicator_model ] && REP=$J
  done
  J=$(sbatch --parsable --job-name=mea_${TASK}_replicator_evaluator --dependency=afterany:$REP --mem=16G --cpus-per-task=4 --time=04:00:00 driver/run_agent.sbatch $TASK $REPO replicator_evaluator)
  echo -e "$TASK\treplicator_evaluator\t$J" | tee -a driver/jobs.tsv
done
