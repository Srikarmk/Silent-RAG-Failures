# Cross-model benchmark on Explorer

Do the NFCorpus findings still hold when another embedding model builds the index? The
findings in question: how much damage F1 (partial upgrade) and F5 (config mismatch) do, how
the negative controls behave, and how the detectors rank. Twelve experiments. Each is one
baseline model on one dataset, run on Northeastern's Explorer cluster (Slurm, partition
`short`, one CPU per task, offline). Every part of a run comes from the cluster: no laptop
parts and no laptop caches.

## Experiments

Windows = (conditions + 1 clean) × 3 seeds × 20 trials. Hours per seed task are estimates,
on one thread, with corpora already encoded by the warm-up. re_embed is 2.6 s per window for
MiniLM-L6 (measured, `results/f5_all.parquet`); the other models are scaled from that by
size: ~5 s for 12-layer 384-d and ~18 s for mpnet-base.

| id | dataset | baseline | F1 replacements | full swaps | CLS-pooling failure | windows | h / seed task |
|---|---|---|---|---|---|---|---|
| nfc_mqa_l6 | NFCorpus | multi-qa-MiniLM-L6 | all-L6, all-L12, bge-s, gte-s | all-L6, bge-s | yes | 4,200 | 1.1 |
| nfc_all_l6 | NFCorpus | all-MiniLM-L6 | mqa-L6, all-L12, bge-s, gte-s | mqa-L6, bge-s | yes | 4,200 | 1.1 |
| nfc_bge_s | NFCorpus | bge-small | mqa-L6, all-L6, all-L12, gte-s | mqa-L6, gte-s | no | 3,900 | 1.9 |
| nfc_gte_s | NFCorpus | gte-small | mqa-L6, all-L6, all-L12, bge-s | mqa-L6, bge-s | yes | 4,200 | 2.1 |
| nfc_mqa_mpnet | NFCorpus | multi-qa-mpnet-cos | all-mpnet, bge-base | all-mpnet, bge-base | yes | 3,000 | 5.0 |
| fiqa_all_l6 | FiQA | all-MiniLM-L6 | as nfc_all_l6 | as nfc_all_l6 | yes | 4,200 | 1.1 |
| fiqa_bge_s | FiQA | bge-small | as nfc_bge_s | as nfc_bge_s | no | 3,900 | 2.0 |
| fiqa_gte_s | FiQA | gte-small | as nfc_gte_s | as nfc_gte_s | yes | 4,200 | 2.1 |
| fiqa_mqa_mpnet | FiQA | multi-qa-mpnet-cos | as nfc_mqa_mpnet | as nfc_mqa_mpnet | yes | 3,000 | 5.1 |
| scifact_bge_s | SciFact | bge-small | as nfc_bge_s | as nfc_bge_s | no | 3,900 | 1.9 |
| scifact_gte_s | SciFact | gte-small | as nfc_gte_s | as nfc_gte_s | yes | 4,200 | 2.1 |
| scifact_mqa_mpnet | SciFact | multi-qa-mpnet-cos | as nfc_mqa_mpnet | as nfc_mqa_mpnet | yes | 3,000 | 5.0 |

Totals: 36 benchmark tasks (12 × 3 seeds), about 91 core-hours. The warm-up adds about 25
core-hours; its longest task is FiQA with mqa-mpnet at 512 tokens, ~5 h. The critical path
is about 10 h (warm-up, then the mpnet benchmark tasks).

The current baseline (multi-qa-MiniLM-L6) is not run on SciFact or FiQA, since final-v1
covers it. all-MiniLM-L12 and all-mpnet-base-v2 are not baselines anywhere: they would
repeat the size and training-data questions below. They still appear as F1 replacements.

## What each experiment asks

**nfc_mqa_l6**: the reference. Does the cluster, with fresh seeds, reproduce the dev results
(dev_full, f5_all)? If detector AUROCs and harmful-window rates match within seed noise, the
setup is sound and every other experiment can be compared with this one. If they don't,
something about the machine or the seeds changed the numbers; stop and find out why before
reading the rest.

**nfc_all_l6**: same architecture and size, but trained on general sentence pairs instead of
QA. If F1/F5 damage and the detector ranking match nfc_mqa_l6, training data doesn't matter
at fixed architecture. If they differ, especially for the score detectors (KS/PSI/QPP), the
findings depend on the score distributions that QA tuning produces.

**nfc_bge_s**: the only CLS-pooled 384-d baseline. It has no CLS-pooling failure: swapping
CLS for CLS changes nothing, but the rows would be labelled harmful. If F5_index_no_normalize
does about the same damage as on the mean-pooled models, the failure doesn't depend on
pooling. If not, how much a missing Normalize hurts depends on how vector length is spread
under CLS pooling.

**nfc_gte_s**: mean-pooled and the same size as bge-small, so it separates pooling from size.
If gte behaves like the MiniLMs and bge doesn't, the difference is pooling. If gte behaves
like bge, it is size or training, not pooling.

**nfc_mqa_mpnet**: 768-d and larger, with the same QA training as the reference, and F1
against 768-d replacements. If damage and detectability match, the findings hold across
model size. If the larger model tolerates a mixed index better (smaller drops at the same
severity), the F1 severity thresholds don't transfer. re_embed costs about 7× as much here,
which changes its cost-benefit either way.

**fiqa_all_l6, fiqa_bge_s, fiqa_gte_s, fiqa_mqa_mpnet**: each asks whether that model's
NFCorpus result survives a different domain (finance forum posts), a corpus 16× larger with
short documents, and sparse qrels. If a model's result matches NFCorpus here, it is not an
artefact of NFCorpus. If it differs, the corpus decides that result, not the model. Short
documents matter most for F5_index_no_normalize, whose damage comes from vector length.
A note on the truncation control: most FiQA posts are under 256 tokens, so re-encoding them
at 512 (H_mixed_truncation_512) changes few rows. A near-zero effect of that control on FiQA
is expected and is not a finding; it only says the control barely touched the index.

**scifact_bge_s, scifact_gte_s, scifact_mqa_mpnet**: biomedical claims with about one relevant
document each, so harmful labels are noisier than on NFCorpus. bge vs gte checks the pooling
comparison within SciFact itself, rather than against final-v1's mqa-L6 (a different run,
machine and set of seeds). mqa-mpnet checks the size result. If they match NFCorpus, the
findings survive sparse qrels. If they don't, detection numbers on sparse-qrels sets need
their own calibration.

## Shared settings

- Retriever: `max_seq_length: 256` for every model, no query prefix (bge included, so
  H_full_swap stays a valid control), normalized embeddings, exact inner-product search, k = 10.
- `window_size: 100`, `trials: 20`, `seeds: [10, 11, 12]`, `min_drop: 0.02`.
- Why seeds 10–12: combined_scores was fit on NFCorpus/MiniLM-L6 seeds 0–6, and the thresholds
  were calibrated on clean NFCorpus windows, so new runs stay off those seeds.
- Severities:
  - F1_partial_upgrade: 0.1–1.0 in steps of 0.1
  - F5_index_no_normalize: 0.01, 0.02, 0.05, then 0.1–1.0 in steps of 0.1
  - F5_query_cls_pooling: 0.1, 0.3, 0.5, 0.7, 0.9 (mean-pooled baselines only)
  - H_mixed_truncation (512 tokens), H_query_topic_shift (5 topics, topic 0) and
    H_query_no_normalize: 0.1, 0.5, 0.9
  - H_full_swap: 1.0
- Detectors: final.yaml's 16 (KS ×4, PSI ×4, QPP ×3, re_embed, both domain classifiers,
  canary, combined_scores). All three datasets have a train split for canary. combined_scores
  was fit on NFCorpus/MiniLM-L6, so on the other baselines it is a transfer test.
- Left out: F2 and F3, llm_judge (a separate small run later), e5 models (the pipeline has no
  passage prefix).
- Models, pinned to a commit:

  | short name | model | revision |
  |---|---|---|
  | mqa-L6 | sentence-transformers/multi-qa-MiniLM-L6-cos-v1 | b207367332321f8e44f96e224ef15bc607f4dbf0 |
  | all-L6 | sentence-transformers/all-MiniLM-L6-v2 | 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 |
  | all-L12 | sentence-transformers/all-MiniLM-L12-v2 | a50ef00143b4d5391434df20ae11632588ac25be |
  | bge-s | BAAI/bge-small-en-v1.5 | 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a |
  | gte-s | thenlper/gte-small | 17e1f347d17fe144873b1201da91788898c639cd |
  | mqa-mpnet | sentence-transformers/multi-qa-mpnet-base-cos-v1 | d51b22a1dfa8184e9258074e56e2875e50612dca |
  | all-mpnet | sentence-transformers/all-mpnet-base-v2 | e8c3b32edf5434bc2275fc9bab85f82640a19130 |
  | bge-base | BAAI/bge-base-en-v1.5 | a5beb1e3e68b9ab74eb54cfd186867f64f240e1a |

## SciFact and FiQA: extension after final-v1

SciFact and FiQA were the held-out sets, evaluated once in final-v1. These runs are an
extension: other baseline models on the same sets. They are exploratory and never used for
tuning: no threshold, weight, severity or setting in this repo may be chosen from them.

- They run through `--final` from an annotated tag, `final-v2` ("Extension after final-v1:
  other baseline models on SciFact/FiQA; exploratory, not used for tuning.").
- Their configs live in `configs/cluster_ext/`, because `--final` only accepts configs under
  `configs/`. The NFCorpus configs live in `experiments/cluster/configs/`.
- The warm-up encodes their corpora without `--final`; it loads the data directly and skips
  run.py's held-out guard. It only writes embeddings to the cache and computes no results,
  so nothing about retrieval quality on these sets is seen before the `--final` runs.
- Compare with final-v1 only at the summary level; never merge parts across the two.

## Run order

1. Commit the configs and scripts. Tag that commit `final-v2` (annotated) and push the tag.
   The cluster checkout stays on that commit for the whole batch.
2. Login node (has internet): `predownload.py` fetches the models and datasets, then checks
   every config offline.
3. Test stage: warm-up and one benchmark task for nfc_mqa_l6 only. Only after it passes does
   anything else get submitted.
4. Warm-up phase 1: the clean corpora, one encode per (dataset, baseline).
5. Warm-up phase 2, after phase 1 succeeds (`afterok`): the other encodes, one per unique
   (dataset, model, kind): F1 replacements, un-normalised index, 512-token re-encode.
6. `chmod -R a-w` on the embeddings cache, so a benchmark task that misses an entry fails
   visibly instead of quietly re-encoding.
7. Benchmark array: 36 tasks, one per (experiment, seed), `--only-seeds`, 12 h limit, at most
   50 running at once. SciFact/FiQA tasks run with `--final`.
8. Merge, once all three seeds of an experiment are in: `run --merge` for NFCorpus, and
   `run --final --merge` for SciFact/FiQA, which also merges the parts' sidecars. Copy the
   results off /scratch, which is purged.

The exact commands are in the next section.

## How to run on Explorer

Files:

| file | what it does |
|---|---|
| `predownload.py` | login node: fetches the models and datasets, then checks every config offline |
| `warmup.py`, `warmup.sbatch` | one array task per unique encode, in two phases; encoding only |
| `run_array.sbatch` | one task per (config, seed); `--final` for `configs/cluster_ext/` |
| `merge.sh` | merges each experiment's three seed parts |

Where things go:
- The clone and the venv live in `$HOME`, which persists. Results (`results/cluster/`) and
  logs (`logs/`) are written inside the clone.
- The Hugging Face cache (`HF_HOME`) and the embedding cache (`SILENT_RAG_CACHE`) live under
  `/scratch/$USER/silent-rag`. The job scripts set both, plus `HF_HUB_OFFLINE=1`,
  `HF_DATASETS_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and one thread per process
  (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`).
- Every job logs its commit, tag, host, start and end time, and elapsed seconds.

Run every block from the clone's root.

### 0. Tag (laptop, once the branch is committed)

```bash
git tag -a final-v2 -m "Extension after final-v1: other baseline models on SciFact/FiQA; exploratory, not used for tuning."
git push origin final-v2
```

### 1. Clone at the tag (Explorer login node)

```bash
git clone --branch final-v2 https://github.com/Srikarmk/Silent-RAG-Failures.git ~/Silent-RAG-Failures
cd ~/Silent-RAG-Failures
git describe --tags --exact-match    # must print final-v2
mkdir -p logs
```

### 2. Virtual environment

```bash
module avail python                  # pick a Python >= 3.10, then use its name below
module load python/3.12
export SRAG_MODULE=python/3.12       # the job scripts load the same module
python -m venv ~/venvs/silent-rag    # the job scripts default to this path (override: SRAG_VENV)
source ~/venvs/silent-rag/bin/activate
pip install --upgrade pip
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt
pip install -e . --no-deps
```

### 3. Download and check offline (login node, needs internet)

```bash
export HF_HOME=/scratch/$USER/silent-rag/hf
export SILENT_RAG_CACHE=/scratch/$USER/silent-rag/cache
mkdir -p "$HF_HOME" "$SILENT_RAG_CACHE"
OMP_NUM_THREADS=1 python experiments/cluster/predownload.py    # must end with "offline check passed"
```

### 4. Test: warm-up and one task for nfc_mqa_l6, seed 10

Warm up nfc_mqa_l6's encodes only (phase 1: 1 task; phase 2: 6 tasks):

```bash
N1=$(python experiments/cluster/warmup.py --count 1 --only nfc_mqa_l6)
J1=$(sbatch --parsable --array=0-$((N1-1)) experiments/cluster/warmup.sbatch 1 nfc_mqa_l6)
N2=$(python experiments/cluster/warmup.py --count 2 --only nfc_mqa_l6)
J2=$(sbatch --parsable --dependency=afterok:$J1 --array=0-$((N2-1)) experiments/cluster/warmup.sbatch 2 nfc_mqa_l6)
```

When both have finished, make the cache read-only and run one benchmark task:

```bash
sacct -j $J1,$J2 --format=JobID,State,Elapsed,MaxRSS
grep -h "new cache files" logs/warmup_${J1}_*.out logs/warmup_${J2}_*.out
chmod -R a-w "$SILENT_RAG_CACHE/embeddings"
JT=$(sbatch --parsable --array=0 --time=3:00:00 experiments/cluster/run_array.sbatch \
       experiments/cluster/configs/nfc_mqa_l6.yaml 10)
```

When it has finished, check it:

```bash
sacct -j $JT --format=JobID,State,Elapsed,MaxRSS
head -n 3 logs/bench_${JT}_0.out; tail -n 2 logs/bench_${JT}_0.out
python - <<'EOF'
import pandas as pd
df = pd.read_parquet("results/cluster/parts/nfc_mqa_l6/seed10.parquet")
windows = df.groupby(["failure", "severity", "trial"]).ngroups
print(f"{len(df)} rows (expect 22400), {windows} windows (expect 1400), "
      f"{df.detector.nunique()} detectors (expect 16), seeds {sorted(df.seed.unique())}, "
      f"run_ids {list(df.run_id.unique())}")
print(df.groupby("detector").cost_s.median().sort_values().tail(4).to_string())
EOF
```

The test passes if all of these hold:
- the job is COMPLETED, with no "Permission denied" in the log. The cache was read-only, so a
  missed entry would have failed the task.
- 22,400 rows, 1,400 windows, 16 detectors, seed 10, one run_id.
- the log shows the final-v2 commit and the host.
- elapsed time is near the estimate (1.1 h; 0.5–2 h is fine), and re_embed's median cost_s is
  near 2.6 s. If either is far off, rescale the hours in the table, and `--time` if needed,
  before the full run.

Then move the test part aside, so the full array writes that seed fresh:

```bash
mkdir -p results/cluster/test
mv results/cluster/parts/nfc_mqa_l6/seed10.parquet results/cluster/test/
```

### 5. Full run: warm-up → read-only cache → array → merge

One submission, chained with `afterok`. Entries cached in the test stage are hit, not
re-encoded.

```bash
chmod -R u+w "$SILENT_RAG_CACHE/embeddings"
N1=$(python experiments/cluster/warmup.py --count 1)
J1=$(sbatch --parsable --array=0-$((N1-1))%50 experiments/cluster/warmup.sbatch 1)
N2=$(python experiments/cluster/warmup.py --count 2)
J2=$(sbatch --parsable --dependency=afterok:$J1 --array=0-$((N2-1))%50 experiments/cluster/warmup.sbatch 2)
JC=$(sbatch --parsable --dependency=afterok:$J2 --partition=short --time=00:10:00 \
       --output=logs/chmod_%j.out --wrap "chmod -R a-w $SILENT_RAG_CACHE/embeddings")
JB=$(sbatch --parsable --dependency=afterok:$JC experiments/cluster/run_array.sbatch)
JM=$(sbatch --parsable --dependency=afterok:$JB experiments/cluster/merge.sh)
echo "warm-up $J1 $J2, chmod $JC, benchmark $JB, merge $JM"
```

Watch it with `squeue -u $USER` and `sacct -j $JB --format=JobID,State,Elapsed,MaxRSS`.

If a benchmark task fails, the merge job never starts (DependencyNeverSatisfied). Fix the
cause, resubmit only that index with `sbatch --array=<i> experiments/cluster/run_array.sbatch`,
then merge by hand with `bash experiments/cluster/merge.sh`. merge.sh skips experiments that
are already merged.

### 6. Copy the results off the cluster

The results and logs are in the clone. What is on /scratch (the HF and embedding caches) can
be rebuilt and gets purged. From the laptop:

```bash
rsync -av <user>@login.explorer.northeastern.edu:Silent-RAG-Failures/results/cluster/ results/cluster/
rsync -av <user>@login.explorer.northeastern.edu:Silent-RAG-Failures/logs/ results/cluster/logs/
```
