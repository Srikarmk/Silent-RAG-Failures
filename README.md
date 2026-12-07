<div align="center">

# Silent Failures

**Detecting retrieval degradation in RAG systems without relevance labels**

![Status](https://img.shields.io/badge/status-complete-10b981?style=flat-square)
![Course](https://img.shields.io/badge/DS5500-Fall%202026-4f46e5?style=flat-square)
![Python](https://img.shields.io/badge/python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)
![Data](https://img.shields.io/badge/data-BEIR-10b981?style=flat-square)

[Project page](https://srikarmk.github.io/Silent-RAG-Failures/) · [Monitoring guide](docs/monitoring_guide.md) · [Results](#held-out-results) · [Screenshots](#screenshots) · [Running it](#running-it) · [Monitoring your own system](#monitoring-your-own-system)

</div>

## Motivation

A RAG system embeds the user's question, finds the most similar documents in a vector index, and passes them to an LLM along with the question. If the retrieval step gets worse, nothing errors out. The system stays up and latency looks normal, but the answers get worse, and usually nobody notices for a while.

A few ways this happens in practice:

- an embedding model gets upgraded, but only part of the corpus is re-embedded
- outdated documents stay in the index next to their replacements
- chunking or preprocessing settings change partway through the corpus
- users start asking about things the corpus doesn't cover

Production systems don't have relevance labels, so you can't just track nDCG. Teams rely on label-free signals instead, like drift statistics or retrieval scores, and it isn't clear which of these actually catch real damage. That is the question this project tries to answer.

**What we released**

1. An open-source benchmark (`python -m silent_rag.run`) that injects retrieval failures at controlled severity and scores label-free detectors against the real nDCG@10 damage
2. Held-out results on SciFact and FiQA, then on four more domains: which check catches which failure, how early, and how often it alarms on harmless changes. They are summarized [below](#held-out-results) and in full in the [monitoring guide](docs/monitoring_guide.md)
3. [`silent-rag-monitor`](#monitoring-your-own-system), a small CLI that runs the cheap checks on your own retrieval logs
4. A [project page](https://srikarmk.github.io/Silent-RAG-Failures/) that replays real windows from the held-out run, so you can watch each check react to each failure

## Approach

We build a standard retrieval pipeline, break it in controlled ways, and check whether each detector notices. The detectors only get what a production system would have: queries, embeddings and similarity scores. The labeled relevance judgments are used for one thing only, measuring how much damage each failure actually caused.

```mermaid
flowchart LR
    A[("Corpus")] --> B["Embed<br/>sentence-transformers"]
    B --> C[("FAISS index")]
    Q["Queries"] --> C
    C --> D["Inject failure<br/>F1–F5, 10%–90% severity"]
    D --> E["Label-free detectors"]
    D --> F["nDCG@10 drop<br/>(uses labels)"]
    E --> G{"Did the detector fire<br/>when the damage was real?"}
    F --> G
```

## Failure families

Each failure is applied at increasing severity, mostly from 10% up to 90% of the corpus or query traffic.

| ID | Failure | Injector | How we simulate it | Where it ran |
|---|---|---|---|---|
| F1 | Partial embedding upgrade | `F1_partial_upgrade` | Part of the index re-embedded with bge-small or all-MiniLM; queries stay on the old model | NFCorpus, SciFact, FiQA |
| F2 | Off-topic documents | `F2_distractors` | Unrelated ArguAna passages added to the collection | NFCorpus, SciFact, FiQA |
| F2 | Stale copies | `F2_stale_twins` | An edited old copy of a relevant document left beside it | NFCorpus |
| F3 | Chunking change | `F3_chunk_fallback` | Part of the corpus re-indexed as chunks, each document scored by its best chunk | MLDR, NFCorpus |
| F4 | Questions outside the corpus | none | Not tested: there is no ground truth for them | |
| F5 | Config mismatch | `F5_index_no_normalize`, `F5_query_cls_pooling` | New documents indexed without normalization; queries encoded with CLS instead of mean pooling | NFCorpus, SciFact, FiQA (index side) |

**F1** replaces a random `severity` fraction of index rows with the same documents embedded by `alt_model`. Queries stay on the clean model. `alt_model` and `alt_revision` (a lowercase 40-character commit hash) have no defaults and must be in the config, and each replacement model gets its own label. F1 rejects an `alt_model` that is the clean model (compared ignoring case, whatever the revisions). It also rejects models that need a document prefix F1 doesn't add: `intfloat/e5-*` and `intfloat/multilingual-e5-*`, whose model cards require `passage: `. Limitations: model names are compared as written, so `all-MiniLM-L6-v2` and `sentence-transformers/all-MiniLM-L6-v2` count as different. The prefix list only blocks the models it names, so an unlisted model that needs a prefix, or an e5 copy under another org, gets through. Models are added to the list only with evidence from their card, and every replacement model is pinned in a reviewed config.

We also run **negative controls**: changes that move the data around without hurting retrieval. A good detector should stay quiet on these, so they tell us its false-alarm rate. Each is the harmless twin of a failure:

| Control | Injector | What changes |
|---|---|---|
| Full model switch | `H_full_swap` | Documents and queries both move to bge-small or all-MiniLM; retrieval improves |
| Mixed truncation | `H_mixed_truncation` | Part of the index re-embedded at 512 tokens instead of 256 |
| Topic shift | `H_query_topic_shift` | Query traffic moves to one topic cluster; the index is unchanged |
| Queries without normalization | `H_query_no_normalize` | Each query's scores are rescaled; the ranking is unchanged |


## Detectors

`python -m silent_rag.run --list` prints every registered detector. They fall into four groups:

| Family | Detectors |
|---|---|
| Score statistics (QPP) | `qpp_max` (top-1 score fell), `qpp_gap`, `qpp_nqc`, `combined_scores` |
| Drift tests on the scores | `ks_*` and `psi_*` on the top-1 score, the mean and spread of the top 10, the gap and the margin |
| Embedding drift | `mmd_query`, `mmd_retrieved_docs`, `domain_classifier_query`, `domain_classifier_retrieved_docs` |
| Active checks | `canary` (fixed queries with known answers), `re_embed` (re-encode a sample of the index), `llm_judge`, `two_stage` (a cheap check gates the judge) |

Most score detectors also come as `<name>_perm`, the same statistic scored by a per-window permutation p-value.

## Evaluation

The ground truth is the drop in **nDCG@10** from the clean baseline. Each check runs on a sampled window of queries, repeated over many trials per condition. A condition counts as harmful when its drop is significant under a paired bootstrap test.

Each detector is scored on:

- **Accuracy**: AUROC for separating harmful conditions from clean and harmless ones
- **Earliness**: the lowest severity at which it fires, at a 5% false-alarm rate
- **False alarms**: how often its default threshold fires on the harmless changes
- **Cost**: compute and API cost per check

We'll also report how big an nDCG@10 drop the common "PSI > 0.25" rule of thumb actually corresponds to.

### Datasets

| Dataset | Size | Used for |
|---|---:|---|
| NFCorpus | 3,633 medical documents | Development. All detector tuning happens here |
| SciFact | 5,183 scientific abstracts | Held-out evaluation |
| FiQA | 57,638 financial forum posts | Held-out evaluation |
| ArguAna | 7,376 debate arguments | Extra held-out evaluation |
| SciDocs | 25,657 scientific papers | Extra held-out evaluation |
| CQADupStack Android | 22,998 Q&A forum posts | Extra held-out evaluation |
| CQADupStack Programmers | 32,176 Q&A forum posts | Extra held-out evaluation |
| MLDR | long documents | Chunking change (F3), development only |

The six held-out sets are never used for tuning, so the final numbers show how well the detectors generalize to data they haven't seen. The four extra domains were added after the SciFact and FiQA run, with new data loaders and nothing else changed (tags `final-v2`, `final-v3`). ArguAna's own 1,298 query documents are dropped from its corpus, and its off-topic documents come from NFCorpus instead of ArguAna. These sets have no training split, so 200 test questions are set aside for canaries and never scored.

## Held-out results

Final run `c287e006fdc2` ([#29](https://github.com/Srikarmk/Silent-RAG-Failures/issues/29)): SciFact and FiQA, 3 seeds × 20 windows of 100 queries per condition, 16 detectors, a window counted as harmful when its nDCG@10 drop is significant and at least 0.02. AUROC of harmful windows against clean and harmless windows, as a range over the two datasets:

| Check | F1 upgrade stalls (bge-small) | F1 (all-MiniLM) | F5 index without normalization | Alarms on a finished upgrade to bge-small |
|---|---|---|---|---|
| `qpp_max` | 0.92–0.96 | 0.92–0.96 | 0.10–0.14 (backwards) | 0% |
| `ks_top1` | 0.61–0.64 | 0.61–0.65 | 1.00 | 100% |
| `re_embed` | 0.87–0.89 | 0.83–0.84 | 0.29 | 100% |
| `canary` | 0.86–0.90 | 0.83–0.87 | 0.88–0.93 | 100% |

So no single check is enough. `qpp_max` is free and catches a stalled upgrade but reads missing normalization backwards, because unnormalized vectors raise scores; a KS test on the same scores catches that one. Off-topic documents (F2) did no measurable harm on the held-out sets, and no score-based check saw them on NFCorpus. Thresholds, false alarms, costs and the reasoning behind each recommendation are in the [monitoring guide](docs/monitoring_guide.md), and the [project page](https://srikarmk.github.io/Silent-RAG-Failures/#replay) replays the windows behind these numbers.

### Four more domains

The same setup on ArguAna, SciDocs and the Android and Programmers forums of CQADupStack, one frozen run per dataset (`configs/final_<dataset>.yaml`). Range over the four:

| Check | F1 upgrade stalls (bge-small) | F1 (all-MiniLM) | F5 index without normalization | Alarms on a finished upgrade to bge-small |
|---|---|---|---|---|
| `qpp_max` | 0.91–0.95 | 0.92–0.97 | 0.02–0.13 (backwards) | 0% |
| `combined_scores` | 0.90–0.96 | 0.87–0.96 | 0.07–0.17 (backwards) | 0% |
| `ks_top1` | 0.60–0.69 | 0.62–0.70 | 1.00 | 100% |
| `re_embed` | 0.88–0.91 | 0.83–0.86 | 0.29–0.31 | 100% |
| `canary` | 0.87–0.93 | 0.86–0.90 | 0.93–0.96 | 100% |

The pattern held on all four. Two things did not. The finished upgrade to bge-small, which improved retrieval everywhere else, made both forums worse (mean nDCG@10 drop 0.034 on Android and 0.012 on Programmers, harmful in 22 and 6 of 60 windows), so a model that is better on average can still be worse for a given collection. And calibration was uneven: `qpp_max` raised false alarms on 7–10% of clean windows on ArguAna and the two forums but 32% on SciDocs. F2 again did no measurable harm.

### Baseline and window size

Our first pass over SciFact is in [`notebooks/scifact_eda.ipynb`](notebooks/scifact_eda.ipynb), using `multi-qa-MiniLM-L6-cos-v1`.

| | Queries | Documents |
|---|---:|---:|
| Median length (tokens) | 21 | 316 |
| Max length (tokens) | 79 | 1,939 |
| Longer than 512 tokens (the model's hard limit) | 0 | 455 (8.8%) |
| Longer than ~250 tokens (what the model was trained on) | 0 | 3,793 (73.2%) |

Query length is not a concern. Document length is: most abstracts are longer than the inputs this model was trained on.

**Baseline.** We kept `multi-qa-MiniLM-L6-cos-v1` and embed title + text truncated at 256 tokens, with no chunking ([#5](https://github.com/Srikarmk/Silent-RAG-Failures/issues/5)). The goal is to evaluate detectors, not to get the best retriever. Clean nDCG@10 with exact cosine search in FAISS:

| Dataset | Test queries | nDCG@10 | 95% bootstrap CI |
|---|---:|---:|---|
| NFCorpus | 323 | 0.292 | 0.259–0.325 |
| SciFact | 300 | 0.546 | 0.496–0.595 |
| FiQA | 648 | 0.360 | 0.332–0.387 |

Truncating at 256 instead of 512 tokens made no significant difference on any of the three.

**Window size.** Each check scores a window of **100 queries** ([#4](https://github.com/Srikarmk/Silent-RAG-Failures/issues/4)). On NFCorpus, that's enough for the paired bootstrap to catch an nDCG@10 drop of about 0.06 in 80% of windows while staying under a 5% false-alarm rate. Windows of 25 or 50 queries only reliably catch drops of 0.10–0.13, and alarm more often than 5%. Both analyses are in [`experiments/baseline/window_size.py`](experiments/baseline/window_size.py).

## Timeline

All six milestones are done. Each has its issues on the [project board](https://github.com/users/Srikarmk/projects/2).

| Due | Milestone | Done when | Status |
|---|---|---|---|
| Oct 18 | [Baseline](https://github.com/Srikarmk/Silent-RAG-Failures/milestone/1) | Model and chunking fixed; clean nDCG@10 with CIs on SciFact, FiQA, NFCorpus | Done |
| Oct 31 | [Failure injection](https://github.com/Srikarmk/Silent-RAG-Failures/milestone/2) | F1–F5 plus negative controls; nDCG@10 drops steadily with severity, negative controls don't | Done (F4 not tested) |
| Nov 11 | [Drift + QPP detectors](https://github.com/Srikarmk/Silent-RAG-Failures/milestone/3) | Implemented and tuned on NFCorpus | Done |
| Nov 18 | [Canary, re-embed, LLM judge](https://github.com/Srikarmk/Silent-RAG-Failures/milestone/4) | Implemented, with cost per check recorded for every detector | Done |
| Nov 24 | [Held-out evaluation](https://github.com/Srikarmk/Silent-RAG-Failures/milestone/5) | AUROC, earliness and false alarms on SciFact and FiQA; heatmap; PSI analysis | Done |
| Dec 1 | [Release](https://github.com/Srikarmk/Silent-RAG-Failures/milestone/6) | Benchmark, monitoring guide, final report | Done (the agentic extension was not attempted) |

## Screenshots

Real output from a fresh clone on 2026-12-05 (macOS, Python 3.14, empty caches). The terminal images are drawn from the captured text by [`docs/screenshots/render_terminal.py`](docs/screenshots/render_terminal.py); the page images are screenshots of the project page.

**Install and test.** The full suite passes from a clean checkout.

![Install and run the tests](docs/screenshots/terminal-install-and-test.svg)

**End-to-end smoke run** (`configs/smoke.yaml`) and its report.

![Smoke run and report](docs/screenshots/terminal-smoke-run.svg)

**The monitor demo** on NFCorpus: clean windows stay quiet, the partial upgrade and the missing normalization alarm, and one window after a harmless full model switch raises a false alarm.

![silent-rag-monitor demo](docs/screenshots/terminal-monitor-demo.svg)

**The replay on the project page.** Twenty clean windows, then twenty after half the SciFact index is re-embedded with bge-small. Every check catches it (19 or 20 of 20 windows), and the KS and PSI tests also alarm on 6 of the 20 clean windows. Red bars are alarms on harmful windows, amber bars alarms on harmless ones.

![Replay of a stalled upgrade](docs/screenshots/site-replay-stalled-upgrade.png)

The same deployment after a finished upgrade, which improves retrieval. KS, PSI, the re-embedding check and the canaries alarm on all 20 windows after it; `qpp_max` stays quiet.

![Replay of a finished upgrade](docs/screenshots/site-replay-finished-upgrade.png)

The results table on the page:

![Held-out results table](docs/screenshots/site-results.png)

## Running it

**Setup** (Python 3.10 or newer; we've run it on 3.14 and 3.15)

```bash
git clone https://github.com/Srikarmk/Silent-RAG-Failures.git
cd Silent-RAG-Failures
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

`pip install -e ".[dev]"` takes the newest releases. For the exact versions we tested with, install `requirements-lock.txt` first (`pip install -r requirements-lock.txt && pip install -e . --no-deps`). A fresh install a day newer than our dev environment (torch 2.15 vs 2.14, newer transformers, pandas and datasets) gave identical nDCG drops and p-values on `configs/dev.yaml`.

On Windows (PowerShell), activate with `.venv\Scripts\Activate.ps1` instead of `source .venv/bin/activate`. If PowerShell refuses to run the script, allow it for the current session first with `Set-ExecutionPolicy -Scope Process RemoteSigned`.

On a Mac, faiss and torch together segfault (exit 139, no error message) unless OpenMP runs one thread. `import silent_rag` sets `OMP_NUM_THREADS=1` and `KMP_DUPLICATE_LIB_OK=TRUE` for you on macOS, unless you've set them yourself. That also limits torch to one thread, so the first embedding of a corpus is slower than it could be; it's how every run so far was made. A script or notebook that imports faiss or torch *before* `silent_rag` still needs them set first.

**Run**

```bash
python -m silent_rag.run --list                                # registered failures and detectors
python -m silent_rag.run --config configs/smoke.yaml           # end-to-end check, a few minutes on a laptop CPU, plus first-time downloads
python -m silent_rag.run --config configs/dev.yaml             # development run, NFCorpus only
python -m silent_rag.run --config configs/final.yaml --final   # held-out run, SciFact + FiQA
python -m silent_rag.run --config configs/final_scidocs.yaml --final   # one extra domain; also arguana, cqadupstack_android, cqadupstack_programmers
python -m silent_rag.eval.report results/dev.parquet           # the tables, as Markdown
```

`configs/dev.yaml` took 26 minutes from a fresh clone with empty caches (M5 Pro, CPU), downloads included. The report prints, for each `min_drop` (0, 0.02 and 0.06 by default, recomputed from the table): how often each condition is harmful, AUROC for every detector and failure with 95% seed CIs, and each detector's false alarms on clean windows and the negative controls, with the earliest detected severity, at a threshold set for 5% false alarms on clean windows. That threshold is set leave-one-seed-out, so each seed is scored against the other seeds' clean windows; the table gives the mean over seeds and the worst seed. `--out report.md` writes it to a file. CI runs `configs/smoke.yaml` and the report on every pull request, on a fresh Ubuntu machine; on a pull request a failure there (usually a Hub download) is a warning, on main it fails.

Datasets (`nfcorpus`, `scifact`, `fiqa`, `arguana`, `scidocs`, `cqadupstack_android`, `cqadupstack_programmers`) download from the Hugging Face Hub at pinned revisions. Corpus embeddings are cached under `cache/embeddings/` (or `$SILENT_RAG_CACHE/embeddings/`), keyed on the model, its revision, the settings that change the vectors and the corpus text itself, so only the first run of a setup embeds the corpus. The runner refuses every held-out set unless `--final` is passed.

**Output.** One parquet file, `results/<config name>.parquet` (or `--out`), with one row per dataset × failure × severity × trial × detector:

| Column | Meaning |
|---|---|
| `run_id` | hash of the config, so rows from different setups never mix |
| `dataset`, `model`, `model_revision` | what was run |
| `failure`, `severity`, `expected_harmful` | the condition; `clean` has severity 0, negative controls have `expected_harmful = False` |
| `seed`, `trial`, `window_size` | which query window was scored |
| `detector`, `score` | the detector's output, higher = more likely broken |
| `ndcg_drop`, `p_value`, `harmful` | ground truth: mean nDCG@k drop on the window, the one-sided paired bootstrap p-value, and `harmful = p_value < alpha and ndcg_drop >= min_drop` |
| `cost_s`, `cost_usd` | time per check, and API cost for the LLM judge |

**Config**

```yaml
datasets: [nfcorpus]
model: sentence-transformers/multi-qa-MiniLM-L6-cos-v1
retriever: {revision: <hub commit>}        # any Retriever argument: normalize, query_prefix, max_seq_length...
failures:                                  # at least one entry
  F1_partial_upgrade_minilm:               # label: the `failure` value in the results table
    injector: F1_partial_upgrade           # registered injector that runs
    severities: [0.1, 0.5, 0.9]            # fraction affected, in (0, 1]
    alt_model: sentence-transformers/all-MiniLM-L6-v2       # other keys go to the constructor
    alt_revision: 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
  # shorthand for an injector without params: F9_my_failure: [0.1, 0.5]  (label = injector name)
detectors: [ks_top1, re_embed]
window_size: 100
trials: 20
seeds: [0, 1, 2]                           # repeats the whole run (windows, reference window, damage) under one run_id
# optional, with defaults: k: 10, alpha: 0.05, min_drop: 0.0
# score_depth: 100 also logs each query's top 100 scores as Observation.deep_scores (ground truth stays at k)
# seed: 0 instead of seeds runs once
```

Labels must be unique (ignoring case and spaces), and can't be `clean` or another injector's registered name. Each label's params are checked against its injector's constructor before anything loads or is embedded.

Detectors that take parameters are listed as `{name: {param: value}}`, e.g. `- re_embed: {sample: 50, metric: l2}`. `re_embed` treats per-doc distances below a noise floor as 0 (`floor`, default 1e-5 for cosine and 5e-3 for l2), so a clean index scores exactly 0 and thresholds should be above 0. One setting per detector per run; use two runs to compare settings.

**Adding a failure.** Put a module in `src/silent_rag/inject/`, subclass `Injector` and register it. The `name` is what `injector:` refers to in the config. The results table records the config label instead.

```python
import dataclasses
from silent_rag.inject.base import Injector, register

@register
class MyFailure(Injector):
    name = "F9_my_failure"
    harmful = True  # False for a negative control

    def apply(self, state, severity, seed):
        emb = state.doc_embeddings.copy()   # never modify state in place
        ...                                 # damage a `severity` fraction, deterministically from `seed`
        return dataclasses.replace(state, doc_embeddings=emb)
```

Config keys other than `injector` and `severities` are passed to the constructor. Don't give a default to anything that changes the damage, so every setting that matters is written in the config. For checks specific to your injector, override the classmethod `check_config(params, run_cfg)` and raise `ValueError`. It runs before any data loads, with the label's params and the clean `model` and `revision`, and the runner reports the error under the label.

Keep query positions fixed. If the failure changes `query_texts`, set `query_embeddings=None` so the runner re-embeds them with the clean model; if it changes how queries are encoded, edit `query_embeddings` yourself (`state.config` is descriptive, nothing reads it to re-encode). The index and query arrays are read-only during a run, so copy before changing them. With chunking, set `parent_ids` and keep `doc_ids`, `doc_texts` and `doc_embeddings` row-aligned.

For each dataset and seed, the runner makes one injector per failure and calls `attach(retriever, state)` on it once, before any `apply`. `state` is the clean, read-only `RetrievalState`, the same object `apply` later receives, so `attach` can read `state.doc_ids` and `state.doc_texts`. The instance is then reused for every severity and trial. Put expensive setup in `attach` (a second model's embeddings for the whole corpus, a re-chunked corpus), keep the result on `self`, and pick rows per trial in `apply`, rather than re-embedding inside every trial. Encode through `Retriever.embed_texts` so the vectors are cached on disk and later seeds reuse them.

**Adding a detector.** Same pattern in `src/silent_rag/detect/`:

```python
from silent_rag.detect.base import Detector, register

@register
class MyDetector(Detector):
    name = "my_detector"

    def fit(self, reference):   # Observation from the clean system
        self.ref = reference.topk_scores[:, 0].mean()

    def score(self, window):    # Observation that may be damaged; higher = more likely broken
        return float(self.ref - window.topk_scores[:, 0].mean())
```

An `Observation` holds what a production system could log (query ids, texts and embeddings, top-k ids and scores, the index rows with their ids and texts, and with `score_depth` set, each query's deeper score list in `deep_scores`) and deliberately no qrels. Treat it as read-only. A detector that needs to re-embed overrides `attach(retriever)`, which gets the clean retriever. The runner makes a fresh detector for each dataset and seed and calls `attach` once, just before `fit()`. New modules in `inject/` and `detect/` are picked up automatically.

## Monitoring your own system

`silent-rag-monitor` runs the benchmark's cheap checks on your own retrieval logs. It needs no relevance labels, no model and no API key. All it reads is the similarity scores of each query's top 10 results. Full docs, and a page that checks a log in your browser: [srikarmk.github.io/Silent-RAG-Failures/docs](https://srikarmk.github.io/Silent-RAG-Failures/docs/).

**Install.** It's on [PyPI](https://pypi.org/project/silent-rag/). The plain install needs only numpy, pandas, SciPy and pyarrow:

```bash
pipx install silent-rag        # the CLI on your PATH; or pip install silent-rag in a venv
```

`demo` and the benchmark embed documents, so they need the `bench` extra (PyTorch, sentence-transformers, FAISS and the datasets library). faiss-cpu has no build for Python 3.15 yet, so install the extra on Python 3.10 to 3.14:

```bash
pipx install --python python3.13 "silent-rag[bench]"
```

**Try it first.** The demo builds logs from NFCorpus, breaks part of them on purpose, and prints what the monitor says next to what really happened to nDCG@10. It downloads about 180 MB the first time.

```bash
silent-rag-monitor demo
```

On our machine both clean windows stayed quiet, all four harmful windows alarmed (two with half the index on another model, two with 10% of documents indexed without normalization), and one of the two windows after a harmless full model switch raised a false alarm.

**On your logs.** Write one JSON line per query, in the order they arrived:

```json
{"query_id": "q1", "scores": [0.71, 0.69, 0.66, 0.65, 0.64, 0.62, 0.61, 0.61, 0.60, 0.58]}
```

Scores are similarities, sorted high to low, at least 10 per query. An optional `time` field labels the windows, and other fields are ignored. Parquet or CSV with `query_id` and `scores` columns work too. If your vector store returns distances, add `--distances`.

```bash
silent-rag-monitor fit    --log last_week.jsonl --out baseline.json        # from a period you trust
silent-rag-monitor burnin --log first_hours.jsonl --baseline baseline.json # optional, see below
silent-rag-monitor check  --log today.jsonl --baseline baseline.json       # exits 1 if anything alarms
```

`fit` uses half the baseline as the reference and the other half to set each alarm threshold, so that 5% of clean windows of 100 queries alarm. Give it at least 1,000 queries. `check` cuts the new log into consecutive windows of 100 and reports which checks alarm, how far the mean top-1 score moved, and what the benchmark saw behind that pattern. `--json` gives the same as JSON, `--html report.html` also writes a self-contained report with a chart per check ([example](https://srikarmk.github.io/Silent-RAG-Failures/docs/example-report.html)), and the exit code (0 quiet, 1 alarm, 2 bad input) lets you run it from cron or CI.

`burnin` re-centres the thresholds on the first 10 windows of live traffic: each threshold becomes the median of the check on those windows plus the distance from the median to the threshold `fit` found. On NFCorpus this cut the worst deployment's false alarms from 13–80% to 10–23% across the score checks (#110, after the freeze, NFCorpus only). The burn-in has to be clean, since a failure already under way would raise the level and hide itself, so run it right after a deploy you have checked. It warns if most burn-in windows already alarm on a check.

The default checks are `qpp_max`, `ks_top1` and `psi_mean10`. `qpp_max` caught partial model upgrades best (AUROC 0.91 to 0.97 on six held-out sets) but only sees scores falling. The other two caught every harmful window of missing normalization, which raises scores. `--checks` picks others, and `silent-rag-monitor checks` lists them.

An alarm means the scores look different from your baseline, not that answers got worse. A full, intended model switch and a change in what users ask set the checks off too. Treat an alarm as the cue to look at a sample of queries or run a quality check, and refit the baseline after any intended change to the model, the index or k.

From Python:

```python
from silent_rag import Monitor

monitor = Monitor.fit(baseline_scores)       # per-query top-10 score lists, or an (n, 10) array
monitor.burn_in(first_clean_scores)          # optional
for window in monitor.check(today_scores):
    print(window.alarm, window.reading())
window = monitor.check_window(last_100)      # one window at a time, from a service
```

## Repository

```text
src/silent_rag/
  types.py            Dataset, RetrievalState, Observation (no labels)
  data.py             BEIR loaders, pinned revisions
  pipeline.py         embed, cache, index, search
  inject/             failure injectors (F1, F2, F3, F5) and the harmless controls (H_*)
  detect/             label-free detectors
  eval/               ground truth (nDCG drop, bootstrap), window-size analysis, results table
  run.py              experiment runner
  monitor.py          silent-rag-monitor: the cheap checks on your own logs
  monitor_demo.py     its NFCorpus demo
configs/              dev.yaml (NFCorpus), final.yaml (held-out), final_<dataset>.yaml (extra domains)
experiments/          one-off analyses (baseline CIs, window size, truncation)
notebooks/            exploration only
site/                 project page (Next.js static export), deployed to GitHub Pages on push to main
docs/                 monitoring guide, screenshots
tests/
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for how we're working.

**Stack:** sentence-transformers, FAISS, scikit-learn, SciPy, DuckDB, matplotlib

## Team

Kameswara Sai Srikar Manda, Alekhya Bulusu, Shane Hussey, Ying-Jen Chiang

DS5500 Capstone, Fall 2026, Northeastern University

## References

1. Lewis et al. [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401). 2020.
2. Thakur et al. [BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663). 2021.
3. Chen et al. [M3-Embedding](https://arxiv.org/abs/2402.03216) (source of MLDR). 2024.
4. Ouyang et al. [HoH: A Dynamic Benchmark for Evaluating the Impact of Outdated Information on RAG](https://arxiv.org/abs/2503.04800). 2025.
5. Zheng et al. [Revisiting RAG Retrievers: An Information Theoretic Benchmark](https://arxiv.org/abs/2602.21553). 2026.
6. Garani. [A Systematic Taxonomy of Failure Modes in Retrieval-Augmented Generation Systems](https://aclanthology.org/2026.trustnlp-main.27/). TrustNLP 2026.
7. Reimers and Gurevych. [Sentence-BERT](https://arxiv.org/abs/1908.10084). EMNLP 2019.
