# Builds the held-out results and the monitor replay for the project page from the frozen
# final run (#29) and the extra held-out runs on other domains. Usage, from the repo root:
#   python site/scripts/make_results.py results/final.parquet results/final_extra.parquet results/final_arguana.parquet
# Writes site/data/heldout.json (bundled into the page) and site/public/data/replay.json
# (fetched by the browser when the replay first plays).
#
# Everything comes from the results table through the package's own scoring, at min_drop
# 0.02 (the report's main setting): AUROC with compute_auroc, alarms against
# out_of_seed_thresholds (each seed's threshold is the 95th percentile of the other seeds'
# clean windows, the rule in the monitoring guide).
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from silent_rag.eval.detector_scoring import compute_auroc
from silent_rag.eval.report import relabel
from silent_rag.eval.thresholds import out_of_seed_thresholds

MIN_DROP = 0.02
SITE = Path(__file__).resolve().parents[1]
TABLE_DETECTORS = ["qpp_max", "ks_top1", "psi_mean10", "combined_scores", "canary", "re_embed",
                   "domain_classifier_retrieved_docs"]
REPLAY_DETECTORS = ["qpp_max", "ks_top1", "psi_mean10", "re_embed", "canary"]
# F2's label names its distractor source (ArguAna, or NFCorpus on ArguAna itself); merged here
FAILURES = ["F1_partial_upgrade_bge", "F1_partial_upgrade_minilm", "F5_index_no_normalize", "F2_distractors"]
CONTROLS = ["H_full_swap_bge", "H_full_swap_minilm", "H_mixed_truncation_512", "H_query_topic_shift", "H_query_no_normalize"]


def r3(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 3)


def read(paths: list[str]) -> pd.DataFrame:
    parts = []
    for p in paths:
        d = pd.read_parquet(p)
        if d.run_id.nunique() != 1:
            raise SystemExit(f"{p}: expected one run")
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    if df.groupby("dataset").run_id.nunique().max() > 1:
        raise SystemExit("a dataset appears in more than one run")
    if df.window_size.nunique() != 1 or df.seed.nunique() != 3 or df.trial.nunique() != 20:
        raise SystemExit("runs differ in window size, seeds or trials")
    df["failure"] = df.failure.where(~df.failure.str.startswith("F2_distractors"), "F2_distractors")
    return relabel(df, MIN_DROP)


def main(paths: list[str]) -> None:
    df = read(paths)
    heldout = {"runs": {ds: d.run_id.iloc[0] for ds, d in df.groupby("dataset")}, "min_drop": MIN_DROP,
               "seeds": int(df.seed.nunique()), "trials": int(df.trial.nunique()),
               "window": int(df.window_size.iloc[0]), "datasets": {}}
    replay = {"min_drop": MIN_DROP, "detectors": REPLAY_DETECTORS, "datasets": {}}

    for ds, d in df.groupby("dataset"):
        one = d[d.detector.eq("qpp_max")]
        harm = (one.groupby(["failure", "severity"])
                   .agg(drop=("ndcg_drop", "mean"), harmful=("harmful", "mean")).reset_index())
        lines = out_of_seed_thresholds(d, 0.05)  # {(detector, seed): threshold}
        auroc = {}
        for det in TABLE_DETECTORS:
            auroc[det] = {}
            for f in FAILURES:
                try:
                    auroc[det][f] = round(float(compute_auroc(d, det, f)), 4)
                except ValueError:  # no harmful windows (F2 on the held-out sets)
                    auroc[det][f] = None
        alarms = {}
        for det in TABLE_DETECTORS:
            g = d[d.detector.eq(det)]
            alarm = g.score.to_numpy() > np.array([lines[(det, s)] for s in g.seed])
            g = g.assign(alarm=alarm)
            alarms[det] = {c: r3(g.loc[g.failure.eq(c) & ~g.harmful, "alarm"].mean()) for c in ["clean", *CONTROLS]}
            alarms[det]["caught"] = {f: {f"{s:g}": r3(x.alarm.mean()) for s, x in g[g.failure.eq(f) & g.harmful].groupby("severity")}
                                     for f in FAILURES}
        heldout["datasets"][ds] = {
            "harm": [{"failure": r.failure, "severity": r.severity, "drop": r3(r.drop), "harmful": r3(r.harmful)}
                     for r in harm.itertuples()],
            "auroc": auroc, "alarms": alarms,
        }

        # replay: every window of the replay detectors, grouped as condition -> seed -> trial
        conds = {}
        for (f, sev), g in d[d.detector.isin(REPLAY_DETECTORS)].groupby(["failure", "severity"]):
            w = g.pivot_table(index=["seed", "trial"], columns="detector", values="score")
            truth = g[g.detector.eq("qpp_max")].set_index(["seed", "trial"])[["ndcg_drop", "harmful"]]
            seeds = {}
            for s in sorted(w.index.get_level_values(0).unique()):
                ws = w.loc[s]
                ts = truth.loc[s]
                seeds[str(s)] = {
                    "scores": {det: [r3(v) for v in ws[det]] for det in REPLAY_DETECTORS},
                    "drop": [r3(v) for v in ts.ndcg_drop],
                    "harmful": [bool(v) for v in ts.harmful],
                }
            key = "clean" if f == "clean" else f"{f}@{sev:g}"
            conds[key] = seeds
        replay["datasets"][ds] = {
            "thresholds": {det: {str(s): r3(lines[(det, s)]) for s in sorted(d.seed.unique())} for det in REPLAY_DETECTORS},
            "conditions": conds,
        }

    (SITE / "data" / "heldout.json").write_text(json.dumps(heldout, separators=(",", ":")))
    (SITE / "public" / "data" / "replay.json").write_text(json.dumps(replay, separators=(",", ":")))
    for ds, x in heldout["datasets"].items():
        print(ds, {det: x["auroc"][det] for det in ["qpp_max", "ks_top1", "re_embed"]})


if __name__ == "__main__":
    main(sys.argv[1:] or ["results/final.parquet"])
