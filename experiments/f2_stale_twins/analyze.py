"""Outdated twins of relevant documents (#11): how much damage, and which checks see it. Dev only, NFCorpus.

From the repository root, after the run in README.md:
    python experiments/f2_stale_twins/analyze.py

Three parts:
1. Damage per severity, from the benchmark windows: mean nDCG@10 drop, and the share of
   windows that are harmful (p < 0.05 and a drop of at least 0.02, #52; also at 0.01).
2. AUROC of every detector, harmful F2_stale_twins windows against clean windows and the
   harmless control windows (compute_auroc, as in the rest of the repo).
3. Where the twins land, on all test questions: the injector applied with the raw seed,
   every question searched against the grown index. How many of the top 10 are twins, the
   share of questions with at least one, and how often a relevant document's own twin ranks
   above it.

Writes CSVs and summary.txt next to the results file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from silent_rag import data
from silent_rag import run as runner
from silent_rag.eval.detector_scoring import compute_auroc
from silent_rag.inject.base import REGISTRY as INJECTORS

ROOT = Path(__file__).resolve().parents[2]
FAILURE = "F2_stale_twins"
HARM_ALPHA = 0.05
K = 10


def damage(df: pd.DataFrame) -> pd.DataFrame:
    one = df[df.detector == df.detector.iloc[0]]  # every detector sees the same windows
    rows = []
    for (failure, severity), g in one[one.failure.isin(["clean", FAILURE])].groupby(["failure", "severity"]):
        rows.append({"failure": failure, "severity": severity, "windows": len(g),
                     "mean_drop": g.ndcg_drop.mean(),
                     "harmful_at_0.02": g.harmful.mean(),  # the run's own label, min_drop 0.02
                     "harmful_at_0.01": ((g.p_value < HARM_ALPHA) & (g.ndcg_drop >= 0.01)).mean()})
    return pd.DataFrame(rows)


def aurocs(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for det in sorted(df.detector.unique()):
        try:
            auc = compute_auroc(df, det, FAILURE)
        except ValueError as e:  # e.g. no harmful window
            auc = np.nan
            print(f"{det}: {e}")
        rows.append({"detector": det, "auroc": auc})
    return pd.DataFrame(rows).sort_values("auroc", ascending=False)


def twins_in_top10(cfg: dict) -> pd.DataFrame:
    runner.load_plugins()
    ds = data.load("nfcorpus")
    retriever = runner.default_retriever(cfg)
    state = runner.read_only(retriever.embed_corpus(ds))
    label = FAILURE
    _, severities, params = runner.failure_params(cfg["failures"])[label]
    inj = INJECTORS[FAILURE](**params)
    inj.qrels = ds.qrels
    inj.attach(retriever, state)
    relevant = [{d for d, g in ds.qrels[q].items() if g >= 1} for q in state.query_ids]
    rows = []
    for severity in severities:
        for seed in runner.run_seeds(cfg):
            grown = runner.read_only(inj.apply(state, severity, seed))
            ids, _, _ = retriever.search(grown, k=len(grown.doc_ids), query_embeddings=state.query_embeddings)
            twinned = {d.removeprefix("stale:") for d in grown.doc_ids[len(state.doc_ids):]}
            for i, ranked in enumerate(ids):
                top = ranked[:K]
                rank = {d: r for r, d in enumerate(ranked)}
                pairs = [d for d in relevant[i] if d in twinned and d in rank]
                rows.append({"severity": severity, "seed": seed,
                             "twins_in_top10": sum(d.startswith("stale:") for d in top),
                             "own_twin_above": np.mean([rank[f"stale:{d}"] < rank[d] for d in pairs]) if pairs else np.nan})
    per_q = pd.DataFrame(rows)
    return per_q.groupby("severity").agg(
        mean_twins_in_top10=("twins_in_top10", "mean"),
        share_with_a_twin_in_top10=("twins_in_top10", lambda s: (s > 0).mean()),
        relevant_doc_below_its_own_twin=("own_twin_above", "mean")).reset_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "experiments" / "f2_stale_twins" / "stale_twins.yaml"))
    parser.add_argument("--results", default=str(ROOT / "results" / "f2_stale_twins" / "stale_twins.parquet"))
    args = parser.parse_args()
    cfg = yaml.load(Path(args.config).read_text(), Loader=runner.UniqueKeyLoader)
    df = pd.read_parquet(args.results)
    if set(df.dataset) != {"nfcorpus"} or cfg["datasets"] != ["nfcorpus"]:
        raise SystemExit("#11 is a dev analysis on NFCorpus only")
    hashed = {**runner.DEFAULTS, **cfg}  # as run() hashes it: one run_id for every seed
    if "seeds" in cfg:
        hashed.pop("seed")
    expected = runner.run_id(hashed)
    if set(df.run_id) != {expected}:
        raise SystemExit(f"results have run_id {sorted(set(df.run_id))}, the config gives {expected}")
    out = Path(args.results).parent

    dmg, auc, top = damage(df), aurocs(df), twins_in_top10(cfg)
    dmg.to_csv(out / "damage.csv", index=False)
    auc.to_csv(out / "auroc.csv", index=False)
    top.to_csv(out / "twins_in_top10.csv", index=False)
    lines = [f"results: {Path(args.results).name} (run_id {expected}), {df.seed.nunique()} seeds", "",
             "damage per severity (benchmark windows of 100 questions)", dmg.round(3).to_string(index=False), "",
             f"AUROC, harmful {FAILURE} windows vs clean and harmless control windows", auc.round(3).to_string(index=False),
             "", "where the twins land (all test questions, raw seed)", top.round(3).to_string(index=False)]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
