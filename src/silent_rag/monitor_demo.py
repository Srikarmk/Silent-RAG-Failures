"""`silent-rag-monitor demo`: the monitor on NFCorpus, with failures injected on purpose.

Uses the smoke config's models (multi-qa-MiniLM-L6-cos-v1, and all-MiniLM-L6-v2 as the
"other" model), ~180 MB downloaded once, a few minutes on a laptop CPU the first time.

1. Retrieves every NFCorpus training query with the clean system and writes the logs a
   team would have: a known-good baseline (60% of the queries) and "today" (the rest).
2. Today has eight windows of 100 queries, two per condition: clean, a partial upgrade
   (half the index re-embedded with all-MiniLM, F1), documents indexed without
   normalization (10% of the index, F5), and a full switch to all-MiniLM, documents and
   queries together, which is harmless.
3. Fits the monitor on the baseline, checks today, and prints the monitor's report next
   to what actually happened to nDCG@10, which the monitor never sees.

Training queries, not test queries, because they are the larger set (the monitor wants a
baseline of 1,000+ queries), and nothing here is a result: the benchmark's numbers come
from the test splits.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from silent_rag import data
from silent_rag.eval.ground_truth import per_query_ndcg
from silent_rag.monitor import Monitor, format_report, read_log
from silent_rag.pipeline import Retriever

MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
REVISION = "b207367332321f8e44f96e224ef15bc607f4dbf0"
ALT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ALT_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
WINDOW = 100
BASELINE_SHARE = 0.6
# (label, injector, params, severity, harmful)
CONDITIONS = [
    ("clean", None, {}, 0.0, False),
    ("partial upgrade, 50% of the index (F1)", "F1_partial_upgrade",
     {"alt_model": ALT_MODEL, "alt_revision": ALT_REVISION}, 0.5, True),
    ("10% of docs indexed without normalization (F5)", "F5_index_no_normalize", {}, 0.1, True),
    ("full switch to all-MiniLM (harmless)", "H_full_swap",
     {"alt_model": ALT_MODEL, "alt_revision": ALT_REVISION}, 1.0, False),
]


def write_log(path: Path, ids, scores) -> None:
    with open(path, "w") as f:
        for q, s in zip(ids, scores):
            f.write(json.dumps({"query_id": q, "scores": [round(float(x), 6) for x in s]}) + "\n")


def demo(out: Path) -> int:
    import importlib.util

    missing = [m for m in ("sentence_transformers", "faiss", "datasets") if importlib.util.find_spec(m) is None]
    if missing:
        raise ValueError(f"the demo runs the benchmark's pipeline, which needs {', '.join(missing)}: "
                         "pip install 'silent-rag[bench]' (fit and check don't need them)")
    from silent_rag.inject.base import REGISTRY as INJECTORS
    from silent_rag.run import load_plugins, read_only, window_queries

    load_plugins()
    out.mkdir(parents=True, exist_ok=True)
    print("loading NFCorpus (training queries) and embedding the corpus; cached after the first run")
    ds = data.load("nfcorpus", split="train")
    retriever = Retriever(MODEL, revision=REVISION, max_seq_length=256)
    state = read_only(retriever.embed_corpus(ds))
    ids, scores, _ = retriever.search(state, k=10, query_embeddings=state.query_embeddings)
    clean_ndcg = per_query_ndcg(ids, state.query_ids, ds.qrels)

    order = np.random.default_rng(0).permutation(len(state.query_ids))
    n_base = int(len(order) * BASELINE_SHARE)
    base_idx, today_pool = order[:n_base], order[n_base:]
    need = 2 * len(CONDITIONS) * WINDOW
    if len(today_pool) < need:
        raise ValueError(f"NFCorpus train has {len(order)} queries, too few for this demo")
    write_log(out / "baseline.jsonl", [state.query_ids[i] for i in base_idx], scores[base_idx])

    today_ids, today_scores, truth = [], [], []
    for c, (label, name, params, severity, harmful) in enumerate(CONDITIONS):
        if name is None:
            damaged = state
        else:
            injector = INJECTORS[name](**params)
            injector.query_pool = [state.query_ids[i] for i in today_pool]
            print(f"preparing: {label}")
            injector.attach(retriever, state)
            damaged = read_only(injector.apply(state, severity, seed=0))
        for w in range(2):
            idx = today_pool[(2 * c + w) * WINDOW:(2 * c + w + 1) * WINDOW]
            t_ids, t_scores, _ = retriever.search(
                damaged, k=10, query_embeddings=window_queries(retriever, state, damaged, idx))
            qids = [state.query_ids[i] for i in idx]
            ndcg = per_query_ndcg(t_ids, qids, ds.qrels)
            today_ids += qids
            today_scores += list(t_scores)
            truth.append((label, harmful, float(clean_ndcg[idx].mean() - ndcg.mean())))
    write_log(out / "today.jsonl", today_ids, today_scores)

    baseline = read_log(out / "baseline.jsonl")
    monitor = Monitor.fit(baseline, window=WINDOW)
    monitor.save(out / "baseline.json")
    results = monitor.check(read_log(out / "today.jsonl"))

    print(f"\nwrote {out}/baseline.jsonl ({len(baseline)} queries), {out}/today.jsonl "
          f"({len(today_ids)}) and {out}/baseline.json\n")
    print("## What the monitor says\n")
    print(format_report(monitor, results, 0))
    print("\n## What actually happened (nDCG@10, which the monitor never sees)\n")
    print("| window | condition | nDCG@10 drop | monitor |")
    print("|---|---|---|---|")
    for i, (r, (label, harmful, drop)) in enumerate(zip(results, truth), 1):
        print(f"| {i} | {label} | {drop:+.3f} | {'ALARM' if r.alarm else '-'} |")
    print(f"\nSame thing on your own logs:\n"
          f"  silent-rag-monitor fit --log {out}/baseline.jsonl --out {out}/baseline.json\n"
          f"  silent-rag-monitor check --log {out}/today.jsonl --baseline {out}/baseline.json --html report.html\n"
          f"Docs: https://srikarmk.github.io/Silent-RAG-Failures/docs/")
    return 0
