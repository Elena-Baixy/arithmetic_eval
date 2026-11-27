#!/bin/bash
# One MechEvalAgent evaluator agent (one prompt, one repo) = one Slurm job.
# Mirrors run_circuit_task() in MechEvalAgent/run_critic.sh; adds -p with
# stream-json output and a fixed session id so token usage can be recorded.
# usage: sbatch [resources] run_agent.sbatch <task> <repo_dir_name> <prompt_name>
#SBATCH --partition=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/net/spaces/chenhao/chai-lab/smallyan/mechevalagent_rerun/logs/%x_%j.out
set -uo pipefail
TASK=$1; REPO_NAME=$2; PROMPT_NAME=$3
R=/net/spaces/chenhao/chai-lab/smallyan/mechevalagent_rerun
REPO=$R/$REPO_NAME
RUN_DIR=$R/runs/${TASK}_claude_rerun
PROMPT_FILE=$R/prompts_filled/$TASK/$PROMPT_NAME.txt
mkdir -p $RUN_DIR/{logs,notebooks,results,usage}

eval "$(grep -E '^export (HF_HOME|HF_TOKEN)=' ~/.bashrc)"
[ -f ~/.secrets ] && . ~/.secrets
source $R/envs/$TASK/bin/activate
export PATH=$HOME/.local/bin:$PATH
export DISABLE_AUTOUPDATER=1 PYTHONUNBUFFERED=1
export SCRIBE_BENCHMARK_RUN_DIR=$RUN_DIR
export UV_CACHE_DIR=$R/envs/.uv_cache PIP_CACHE_DIR=$R/envs/.pip_cache
export TOKENIZERS_PARALLELISM=false

SESSION_ID=$(python -c "import uuid; print(uuid.uuid4())")
echo "$SESSION_ID" > $RUN_DIR/usage/${PROMPT_NAME}.session_id
echo "host=$(hostname) job=$SLURM_JOB_ID task=$TASK prompt=$PROMPT_NAME session=$SESSION_ID start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU"
claude --version

cd $RUN_DIR
TMP=$(mktemp)
{
  echo "Start a new session for circuit analysis"
  echo ""
  echo "IMPORTANT: Before starting, set up the correct working directory by running:"
  echo "import os"
  echo "os.chdir('$RUN_DIR')"
  echo ""
  echo "Please execute the following task:"
  echo ""
  cat "$PROMPT_FILE"
  echo ""
  echo "You should use GPU compute if available by checking if 'cuda' is available."
  echo ""
  echo "Please complete this task and save your results. DO NOT resume the session in the same notebook, create a new session to continue the task."
} > $TMP
cp $TMP $RUN_DIR/logs/${PROMPT_NAME}_claude.prompt.txt

# Keep the log of an earlier attempt (node failure, requeue or resubmission) so its tokens are still counted.
S=$RUN_DIR/logs/${PROMPT_NAME}_claude.stream.jsonl
if [ -s "$S" ]; then N=1; while [ -e "${S%.jsonl}.attempt$N.jsonl" ]; do N=$((N+1)); done; mv "$S" "${S%.jsonl}.attempt$N.jsonl"; fi
START=$(date +%s)
{ cat $TMP; echo; } | scribe claude --dangerously-skip-permissions \
    -p --output-format stream-json --verbose --session-id "$SESSION_ID" \
    --strict-mcp-config --setting-sources project,local --model claude-fable-5-2 \
    > $RUN_DIR/logs/${PROMPT_NAME}_claude.stream.jsonl 2> $RUN_DIR/logs/${PROMPT_NAME}_claude.stderr.log
RC=$?
END=$(date +%s)
rm -f $TMP
echo "exit=$RC seconds=$((END-START)) end=$(date -Is)"
echo "{\"task\":\"$TASK\",\"prompt\":\"$PROMPT_NAME\",\"session_id\":\"$SESSION_ID\",\"slurm_job\":\"$SLURM_JOB_ID\",\"exit_code\":$RC,\"wall_seconds\":$((END-START))}" > $RUN_DIR/usage/${PROMPT_NAME}.meta.json
tail -n 1 $RUN_DIR/logs/${PROMPT_NAME}_claude.stream.jsonl | head -c 3000
exit $RC
