"""Why is the nDCG@10 drop smaller at 100% replaced than at 90%? (#71) Dev only, NFCorpus.

From the repository root:
    python experiments/f1_mixed_index/analyze.py

Hypothesis (#71): below 100% the index mixes two vector spaces, and one subset of rows outranks
the other regardless of relevance. At 100% the index is at least internally consistent.

It predicts two things that could each come out the other way:
1. Top 10 composition. If one space outranks the other, the share of a question's top 10 that
   comes from replaced rows is far from the share of the index that was replaced.
2. Who is hurt. If the unreplaced (baseline-space) rows win, then at 90% a question whose relevant
   documents were all replaced loses much more than one whose relevant documents were all kept,
   and the gap closes at 100%, where nothing is left in the baseline space to outrank them.

Uses the F1 grid of experiments/analysis_f1/analysis_f1.yaml (four replacement models, severity
0.1-1.0, seeds 0-9), every NFCorpus test question, the injector applied with the raw seed as
eval.all_test_questions does. Writes CSVs and summary.txt to results/f1_mixed_index/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from silent_rag import data
from silent_rag import run as runner
from silent_rag.eval.ground_truth import per_query_ndcg
from silent_rag.inject.base import REGISTRY as INJECTORS

ROOT = Path(__file__).resolve().parents[2]
K = 10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "experiments" / "analysis_f1" / "analysis_f1.yaml"))
    parser.add_argument("--out", default=str(ROOT / "results" / "f1_mixed_index"))
    args = parser.parse_args()
    cfg = yaml.load(Path(args.config).read_text(), Loader=runner.UniqueKeyLoader)
    if cfg["datasets"] != ["nfcorpus"]:
        raise SystemExit(f"#71 is a dev analysis on NFCorpus only, got {cfg['datasets']}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runner.load_plugins()
    ds = data.load("nfcorpus")
    retriever = runner.default_retriever(cfg)
    state = runner.read_only(retriever.embed_corpus(ds))
    if state.parent_ids is not None:
        raise SystemExit("expects one row per document (no chunking)")
    n_docs = len(state.doc_ids)
    row_of = {d: i for i, d in enumerate(state.doc_ids)}
    qv = state.query_embeddings
    base_ids, _, _ = retriever.search(state, k=K, query_embeddings=qv)
    base_ndcg = per_query_ndcg(base_ids, state.query_ids, ds.qrels, K)
    relevant = [[row_of[d] for d, g in ds.qrels[q].items() if g >= 1 and d in row_of] for q in state.query_ids]

    rows = []
    for label, (name, severities, params) in runner.failure_params(cfg["failures"]).items():
        inj = INJECTORS[name](**params)
        inj.attach(retriever, state)
        for severity in severities:
            for seed in runner.run_seeds(cfg):
                replaced = np.zeros(n_docs, bool)
                replaced[inj.replaced_document_row_indices(n_docs, severity, seed)] = True
                modified = runner.read_only(inj.apply(state, severity, seed))
                ids, scores, _ = retriever.search(modified, k=K, query_embeddings=qv)
                top_rows = np.array([[row_of[d] for d in r] for r in ids])
                ndcg = per_query_ndcg(ids, state.query_ids, ds.qrels, K)
                for i, q in enumerate(state.query_ids):
                    rel = relevant[i]
                    share_rel = np.mean(replaced[rel]) if rel else np.nan
                    rows.append({
                        "failure": label, "severity": float(severity), "seed": seed, "question_id": q,
                        "top10_replaced_share": replaced[top_rows[i]].mean(),
                        "relevant_replaced_share": share_rel,
                        "drop": base_ndcg[i] - ndcg[i], "baseline_ndcg10": base_ndcg[i],
                    })
    per_q = pd.DataFrame(rows)
    per_q.to_parquet(out / "per_question.parquet")

    # 1. composition: share of the top 10 from replaced rows vs share of the index replaced
    comp = per_q.groupby(["failure", "severity"]).top10_replaced_share.mean().unstack("failure")

    # 2. who is hurt: questions whose relevant documents were all replaced vs all kept
    def group(s):
        return np.where(s == 1, "all relevant replaced", np.where(s == 0, "all relevant kept",
                        np.where(s > 0, "some replaced", "no relevant")))
    per_q["relevant"] = group(per_q.relevant_replaced_share)
    hurt = (per_q[per_q.relevant != "no relevant"]
            .groupby(["failure", "severity", "relevant"]).drop.agg(["mean", "size"]).reset_index())
    comp.to_csv(out / "top10_composition.csv")
    hurt.to_csv(out / "drop_by_relevant_replaced.csv", index=False)

    pd.set_option("display.width", 220)
    sev = [0.5, 0.7, 0.8, 0.9, 1.0]
    lines = ["share of the top 10 from replaced rows (mean over questions and seeds); the index share is the severity",
             comp.round(3).to_string(), "",
             "mean nDCG@10 drop by where a question's relevant documents ended up (n = question x seed)",
             hurt[hurt.severity.isin(sev)].pivot_table(index=["failure", "severity"], columns="relevant",
                                                        values="mean").round(3).to_string(),
             "", "counts", hurt[hurt.severity.isin(sev)].pivot_table(
                 index=["failure", "severity"], columns="relevant", values="size").to_string()]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
