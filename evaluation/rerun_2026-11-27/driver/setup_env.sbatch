#!/bin/bash
#SBATCH --job-name=mea_env
#SBATCH --partition=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/net/spaces/chenhao/chai-lab/smallyan/mechevalagent_rerun/logs/%x_%j.out
set -euo pipefail
R=/net/spaces/chenhao/chai-lab/smallyan/mechevalagent_rerun
export UV_CACHE_DIR=$R/envs/.uv_cache
export PIP_CACHE_DIR=$R/envs/.pip_cache
PY=/net/spaces/chenhao/chai-lab/miniconda3/bin/python
$PY -m venv $R/envs/_uv
$R/envs/_uv/bin/pip install -q uv
UV=$R/envs/_uv/bin/uv
for T in filter interpdetect arithmetic; do
  V=$R/envs/$T
  [ -x $V/bin/python ] || $UV venv --python $PY --seed $V
  $UV pip install --python $V/bin/python \
    "torch>=2.6,<2.9" "transformers>=4.55,<4.58" accelerate datasets sentencepiece protobuf \
    numpy pandas scipy scikit-learn matplotlib seaborn tqdm einops pyyaml dataclasses-json \
    nnsight transformer-lens sentence-transformers xgboost feature-engine nltk python-dotenv \
    openai networkx ipykernel jupyter-server nbformat nbconvert uv \
    "git+https://github.com/davidbau/baukit" -e $R/scribe
  $V/bin/python -c "import torch, transformers, scribe; print('$T', torch.__version__, transformers.__version__)"
  (source $V/bin/activate && which scribe python)
done
echo ENV_DONE
