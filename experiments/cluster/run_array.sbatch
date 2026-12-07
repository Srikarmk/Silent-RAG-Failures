#!/bin/bash
# Cross-model benchmark (experiments/cluster/README.md): one array task per (config, seed),
# after the warm-up, with the embedding cache read-only. Submit from the repo root:
#   sbatch --dependency=afterok:<job> experiments/cluster/run_array.sbatch
# One task (the test stage): pass the config and seed; the array index is then ignored:
#   sbatch --array=0 --time=3:00:00 experiments/cluster/run_array.sbatch experiments/cluster/configs/nfc_mqa_l6.yaml 10
# Configs under configs/cluster_ext/ (SciFact/FiQA) run with --final, so the checkout must be
# the committed, tagged final-v2 commit (run.check_frozen).
#SBATCH --job-name=srag-bench
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --array=0-35%50
#SBATCH --output=logs/bench_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"

SEEDS=(10 11 12)
if (($# == 2)); then
  CONFIG=$1
  SEED=$2
else
  CONFIGS=(experiments/cluster/configs/*.yaml configs/cluster_ext/*.yaml)
  if ((${#CONFIGS[@]} != 12)); then
    echo "expected 12 configs, found ${#CONFIGS[@]}: ${CONFIGS[*]}" >&2
    exit 1
  fi
  i=${SLURM_ARRAY_TASK_ID:?run as an array job, or pass CONFIG SEED}
  CONFIG=${CONFIGS[i / ${#SEEDS[@]}]}
  SEED=${SEEDS[i % ${#SEEDS[@]}]}
fi
ID=$(basename "$CONFIG" .yaml)
OUT=results/cluster/parts/$ID/seed$SEED.parquet
FINAL=()
case "$CONFIG" in configs/cluster_ext/*) FINAL=(--final) ;; esac

ROOT_SCRATCH=/scratch/$USER/silent-rag
export HF_HOME=$ROOT_SCRATCH/hf
export SILENT_RAG_CACHE=$ROOT_SCRATCH/cache
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
if [[ -n "${SRAG_MODULE:-}" ]]; then module load "$SRAG_MODULE"; fi
source "${SRAG_VENV:-$HOME/venvs/silent-rag}/bin/activate"

echo "commit: $(git rev-parse HEAD) ($(git describe --tags --exact-match 2>/dev/null || echo untagged))"
echo "host: $(hostname)  start: $(date -Is)"
echo "config: $CONFIG  seed: $SEED  out: $OUT  ${FINAL[*]:-}"
mkdir -p "$(dirname "$OUT")"
start=$(date +%s)
python -m silent_rag.run --config "$CONFIG" ${FINAL[@]+"${FINAL[@]}"} --only-seeds "$SEED" --out "$OUT"
echo "end: $(date -Is)  elapsed_s: $(($(date +%s) - start))"
