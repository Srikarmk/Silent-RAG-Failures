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
3. Test stage: warm-up and one benchmark task for nfc_mqa_l6 only. The exact commands will be
   in the test plan below (step 5).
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
