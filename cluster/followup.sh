#!/bin/bash
# usage (from the repo root, with HF_HOME set): sbatch -p <partition> --gres=gpu:<type>:1 cluster/followup.sh <gpu_label> <target> <skip|hf|blocks|pairs|ctx|order>
# exploratory timings after the freeze on every 2nd test prompt; all modes but hf refit the cost model on this node first, as the confirmatory job does
# pairs takes the other half of the test prompts, which no earlier run timed, and keeps its own cost file
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 05:30:00
#SBATCH -o data/slurm/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
GPU=$1 T=$2 NAME=$(basename $2) MODE=$3 OUT=data/followup
nvidia-smi --query-gpu=name --format=csv,noheader | grep -i "${GPU%p}" || { echo gpu is not $GPU; exit 1; }
hostname
mkdir -p $OUT
COST=$OUT/cost_${GPU}_${NAME}.json OFFSET=0
[ $MODE = pairs ] || [ $MODE = ctx ] || [ $MODE = order ] && COST=$OUT/cost_${MODE}_${GPU}_${NAME}.json OFFSET=1
[ $MODE != hf ] && $PY -m llm_serving_engine.cost --target $T --dtype bfloat16 --out $COST | tail -12
PYTHONPATH=src $PY experiments/followup.py --mode $MODE --target $T --logs data/logs_test/$NAME --cost $COST --tune-logs data/logs/$NAME --offset $OFFSET --out $OUT/${MODE}_${GPU}_${NAME}.json
