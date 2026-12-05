"""Does a larger reference window narrow the per-deployment false alarms? (#96) Dev only, NFCorpus.

From the repository root:
    python experiments/reference_size/run.py
    python experiments/reference_size/analyze.py

Every seed is a deployment. Its detectors are fit on a reference window of R clean questions,
R in REFERENCE_SIZES, and scored on windows of 100. A pooled threshold (the 95th percentile of
the other deployments' clean windows, #91) averages ~5% false alarms but reaches 20-80% on
some deployments, because each one fits on its own small reference window. If the spread comes
from that, a larger reference window should narrow it.

NFCorpus's test split has 323 questions, too few for a 400-question reference plus windows of
100, so this uses the train split (~2,600 questions), as `silent-rag-monitor demo` does. Each
seed's references are nested (its first 100, 200, 400 questions of one permutation) and every
scored window is drawn from the questions after the first 400, so all reference sizes score
exactly the same windows. Clean windows, and F1 windows (bge-small and all-MiniLM at 0.5) with
ground truth from the paired bootstrap, as the runner does. Writes results/reference_size/scores.parquet.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from silent_rag import data
from silent_rag import run as runner
from silent_rag.detect.base import REGISTRY as DETECTORS
from silent_rag.eval.ground_truth import paired_bootstrap, per_query_ndcg
from silent_rag.inject.base import REGISTRY as INJECTORS

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_SIZES = (100, 200, 400)
WINDOW = 100
SEEDS = range(20)
CLEAN_TRIALS, F1_TRIALS = 40, 20
SEVERITY = 0.5
ALPHA, MIN_DROP = 0.05, 0.02
K = 10
DETECTOR_NAMES = ["ks_top1", "ks_gap", "ks_mean10", "ks_std10", "psi_top1", "psi_gap", "psi_mean10", "psi_std10",
                  "qpp_max", "qpp_nqc", "qpp_gap"]
F1 = {"F1_bge": {"alt_model": "BAAI/bge-small-en-v1.5", "alt_revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"},
      "F1_minilm": {"alt_model": "sentence-transformers/all-MiniLM-L6-v2",
                    "alt_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "results" / "reference_size" / "scores.parquet"))
    args = parser.parse_args()
    cfg = yaml.load((ROOT / "configs" / "dev.yaml").read_text(), Loader=runner.UniqueKeyLoader)
    runner.load_plugins()
    ds = data.load("nfcorpus", split="train")
    retriever = runner.default_retriever(cfg)
    state = runner.read_only(retriever.embed_corpus(ds))
    n = len(state.query_ids)
    ids, scores, q = retriever.search(state, k=K, query_embeddings=state.query_embeddings)
    clean_ndcg = per_query_ndcg(ids, state.query_ids, ds.qrels, K)
    docs = runner.doc_tuples(state)
    params = runner.detector_params(DETECTOR_NAMES)
    classes = runner.lookup(DETECTORS, params, "detector")
    injectors = {}
    for label, p in F1.items():
        injectors[label] = INJECTORS["F1_partial_upgrade"](**p)
        injectors[label].attach(retriever, state)

    rows = []
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(n)
        pool = order[max(REFERENCE_SIZES):]
        fitted = {}
        for r in REFERENCE_SIZES:
            ref = order[:r]
            obs = runner.observe(state, ref, [ids[i] for i in ref], scores[ref], q[ref], docs)
            for name, cls in classes.items():
                det = cls(**params[name])
                det.attach(retriever)
                det.fit(obs)
                fitted[(r, name)] = det
        windows = []
        for trial in range(CLEAN_TRIALS):
            idx = np.random.default_rng([seed, trial]).choice(pool, WINDOW, replace=False)
            obs = runner.observe(state, idx, [ids[i] for i in idx], scores[idx], q[idx], docs)
            windows.append(("clean", trial, obs, np.nan, False))
        for label, inj in injectors.items():
            for trial in range(F1_TRIALS):
                idx = np.random.default_rng([seed, trial]).choice(pool, WINDOW, replace=False)
                damaged = runner.read_only(inj.apply(state, SEVERITY, seed=runner.injector_seed(seed, trial)))
                d_ids, d_scores, d_q = retriever.search(damaged, k=K, query_embeddings=q[idx])
                asked = [state.query_ids[i] for i in idx]
                drop, p = paired_bootstrap(clean_ndcg[idx], per_query_ndcg(d_ids, asked, ds.qrels, K), seed=trial)
                obs = runner.observe(damaged, idx, d_ids, d_scores, d_q, docs)
                windows.append((label, trial, obs, drop, bool(p < ALPHA and drop >= MIN_DROP)))
        for kind, trial, obs, drop, harmful in windows:
            for (r, name), det in fitted.items():
                rows.append({"seed": seed, "reference_size": r, "failure": kind, "trial": trial, "detector": name,
                             "score": float(det.score(obs)), "ndcg_drop": drop, "harmful": harmful})
        print(f"seed {seed} done", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
