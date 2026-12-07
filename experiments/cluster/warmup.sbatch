#!/bin/bash
# Warm-up for the cross-model benchmark (experiments/cluster/README.md): one array task per
# unique encode, written to $SILENT_RAG_CACHE. Arguments: PHASE (1 or 2), then optional config
# ids to limit it to (the test stage uses nfc_mqa_l6). Submit from the repo root; the array
# range comes from warmup.py --count:
#   N=$(python experiments/cluster/warmup.py --count 1)
#   sbatch --array=0-$((N-1))%50 experiments/cluster/warmup.sbatch 1
#SBATCH --job-name=srag-warmup
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/warmup_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"

PHASE=${1:?usage: warmup.sbatch PHASE [CONFIG_ID ...]}
shift
ONLY=()
if (($# > 0)); then ONLY=(--only "$@"); fi

ROOT_SCRATCH=/scratch/$USER/silent-rag
export HF_HOME=$ROOT_SCRATCH/hf
export SILENT_RAG_CACHE=$ROOT_SCRATCH/cache
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
if [[ -n "${SRAG_MODULE:-}" ]]; then module load "$SRAG_MODULE"; fi
source "${SRAG_VENV:-$HOME/venvs/silent-rag}/bin/activate"

echo "commit: $(git rev-parse HEAD) ($(git describe --tags --exact-match 2>/dev/null || echo untagged))"
echo "host: $(hostname)  start: $(date -Is)  phase: $PHASE  task: ${SLURM_ARRAY_TASK_ID:?run as an array job}"
start=$(date +%s)
python experiments/cluster/warmup.py --phase "$PHASE" --task "$SLURM_ARRAY_TASK_ID" ${ONLY[@]+"${ONLY[@]}"}
echo "end: $(date -Is)  elapsed_s: $(($(date +%s) - start))"
