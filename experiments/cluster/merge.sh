#!/bin/bash
# Merge each experiment's three seed parts into results/cluster/<id>.parquet
# (experiments/cluster/README.md). SciFact/FiQA parts merge with --final, which also merges
# their sidecars and refuses parts from different commits, tags or configs. Run it from the
# repo root, on the login node or as a job:
#   bash experiments/cluster/merge.sh
#   sbatch --dependency=afterok:<array job> experiments/cluster/merge.sh
# An experiment missing a part is skipped (exit 1 at the end); one already merged is left alone.
#SBATCH --job-name=srag-merge
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/merge_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
if [[ -n "${SRAG_MODULE:-}" ]]; then module load "$SRAG_MODULE"; fi
source "${SRAG_VENV:-$HOME/venvs/silent-rag}/bin/activate"

SEEDS=(10 11 12)
failed=0
for CONFIG in experiments/cluster/configs/*.yaml configs/cluster_ext/*.yaml; do
  ID=$(basename "$CONFIG" .yaml)
  OUT=results/cluster/$ID.parquet
  PARTS=()
  MISSING=()
  for s in "${SEEDS[@]}"; do
    p=results/cluster/parts/$ID/seed$s.parquet
    if [[ -f $p ]]; then PARTS+=("$p"); else MISSING+=("$p"); fi
  done
  if ((${#MISSING[@]} > 0)); then
    echo "SKIP $ID: missing ${MISSING[*]}"
    failed=1
    continue
  fi
  if [[ -e $OUT ]]; then
    echo "SKIP $ID: $OUT already exists"
    continue
  fi
  FINAL=()
  case "$CONFIG" in configs/cluster_ext/*) FINAL=(--final) ;; esac
  python -m silent_rag.run ${FINAL[@]+"${FINAL[@]}"} --merge "${PARTS[@]}" --out "$OUT" || failed=1
done
exit $failed
