"""Calibrate each deployment on its own first clean windows? (#96) Dev only, NFCorpus.

From the repository root, after the run in README.md:
    python experiments/per_seed_calibration/analyze.py

Every seed is a deployment: it fits its detectors on its own 100-query reference window,
and 30-90% of a clean score's spread is between seeds (#91). A threshold pooled over
other seeds holds ~5% false alarms on average but not on every seed. Three rules for a
seed's alarm threshold, all aiming at 5% false alarms on clean windows:

- pooled: the 95th percentile of the other seeds' clean windows (#91, out_of_seed_thresholds)
- burn-in quantile: the 95th percentile of this seed's own first N clean windows
- burn-in shift: this seed's level plus the pooled spread. Each seed's clean scores are
  measured from the median of its own first N clean windows; the threshold is this seed's
  burn-in median plus the 95th percentile of the other seeds' measured-from-median scores.
  It keeps the pooled tail, which N windows can't estimate, and moves it to this seed's level.

Scored per seed, on the same windows for every rule and N:
- false alarms on clean windows the burn-in never saw (trials 20-59 of the clean run)
- false alarms on the harmless windows of each negative control (#76), and the share of
  harmful F1 windows caught, both from the full dev run (#79), which has 20 windows per seed

Ground truth: harmful = p < 0.05 and nDCG@10 drop >= 0.02 (#52), recomputed from the stored
p_value and ndcg_drop. Writes rules.csv, per_seed.csv and summary.txt next to the clean run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FALSE_ALARM = 0.05
HARM_ALPHA, MIN_DROP = 0.05, 0.02
BURN_IN = (5, 10, 20)
TEST_FROM = 20  # clean trials 20+ are never in a burn-in, so every rule is scored on them
DETECTORS = ["qpp_max", "ks_top1", "ks_mean10", "psi_top1", "psi_mean10", "qpp_nqc", "qpp_gap",
             "ks_std10", "psi_std10", "ks_gap", "psi_gap"]


def load(clean_path: Path, dev_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean windows from the clean run; controls and F1 from the full dev run."""
    clean = pd.read_parquet(clean_path)
    dev = pd.read_parquet(dev_path)
    for name, d in (("clean run", clean), ("dev run", dev)):
        if set(d.dataset.unique()) != {"nfcorpus"}:
            raise SystemExit(f"#96 is a dev analysis on NFCorpus only; the {name} has {sorted(d.dataset.unique())}")
    clean = clean[clean.failure.eq("clean") & clean.detector.isin(DETECTORS)]
    dev = dev[dev.detector.isin(DETECTORS)].copy()
    dev["harmful"] = (dev.p_value < HARM_ALPHA) & (dev.ndcg_drop >= MIN_DROP)
    # the two runs share clean windows 0-19: they have to agree, or the runs aren't comparable
    key = ["detector", "seed", "trial"]
    shared = clean.merge(dev[dev.failure.eq("clean")], on=key, suffixes=("", "_dev"))
    if len(shared) == 0 or not np.allclose(shared.score, shared.score_dev, atol=1e-9):
        raise SystemExit("the clean run's first 20 trials don't match dev_full's clean windows")
    return clean, dev


def thresholds(clean: pd.DataFrame, rule: str, n: int | None = None, rate: float = FALSE_ALARM) -> pd.Series:
    """Alarm threshold per (detector, seed) under one rule."""
    out = {}
    for det, g in clean.groupby("detector"):
        medians = g[g.trial < (n or 0)].groupby("seed").score.median() if n else None
        for seed in sorted(g.seed.unique()):
            own, others = g[g.seed == seed], g[g.seed != seed]
            if rule == "pooled":
                t = np.quantile(others.score, 1 - rate)
            elif rule == "burn-in quantile":
                t = np.quantile(own[own.trial < n].score, 1 - rate)
            elif rule == "burn-in shift":
                t = medians[seed] + np.quantile(others.score - others.seed.map(medians), 1 - rate)
            else:
                raise ValueError(f"unknown rule {rule!r}")
            out[(det, seed)] = float(t)
    return pd.Series(out, name="threshold").rename_axis(["detector", "seed"])


def scored(clean: pd.DataFrame, dev: pd.DataFrame, lines: pd.Series) -> pd.DataFrame:
    """Per detector and seed: clean false alarms on held-back windows, false alarms on each
    control's harmless windows, and the share of harmful F1 windows caught."""
    def above(d):
        return d.score > pd.Series(list(zip(d.detector, d.seed)), index=d.index).map(lines)

    test = clean[clean.trial >= TEST_FROM]
    rows = test.assign(alarm=above(test)).groupby(["detector", "seed"]).alarm.mean().rename("clean").to_frame()
    controls = dev[~dev.expected_harmful & dev.failure.ne("clean") & ~dev.harmful]
    for c, g in controls.groupby("failure"):
        rows[c] = g.assign(alarm=above(g)).groupby(["detector", "seed"]).alarm.mean()
    f1 = dev[dev.failure.str.startswith("F1") & dev.harmful]
    rows["F1 caught"] = f1.assign(alarm=above(f1)).groupby(["detector", "seed"]).alarm.mean()
    return rows


def compare(clean: pd.DataFrame, dev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rules = [("pooled", None)] + [(r, n) for r in ("burn-in quantile", "burn-in shift") for n in BURN_IN]
    per_seed, summary = [], []
    for rule, n in rules:
        label = rule if n is None else f"{rule}, N={n}"
        s = scored(clean, dev, thresholds(clean, rule, n)).reset_index().assign(rule=label)
        per_seed.append(s)
        controls = [c for c in s.columns if c.startswith("H_")]
        for det, g in s.groupby("detector"):
            summary.append({"detector": det, "rule": label,
                            "clean, mean": g.clean.mean(), "clean, worst seed": g.clean.max(),
                            "controls, mean": g[controls].mean(axis=1).mean(),
                            "F1 caught, mean": g["F1 caught"].mean()})
    # detectors in DETECTORS order, rules in the order above
    summary = pd.DataFrame(summary)
    summary = summary.sort_values("detector", key=lambda d: d.map(DETECTORS.index), kind="stable")
    return summary.reset_index(drop=True), pd.concat(per_seed, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", default=str(ROOT / "results" / "per_seed_calibration" / "clean_windows.parquet"))
    parser.add_argument("--dev", default=str(ROOT / "results" / "dev_full.parquet"))
    args = parser.parse_args()
    clean, dev = load(Path(args.clean), Path(args.dev))
    summary, per_seed = compare(clean, dev)
    out = Path(args.clean).parent
    summary.to_csv(out / "rules.csv", index=False)
    per_seed.to_csv(out / "per_seed.csv", index=False)
    pd.set_option("display.width", 220)
    text = (f"clean windows: {Path(args.clean).name} (run {clean.run_id.iloc[0]}), {clean.seed.nunique()} seeds, "
            f"burn-in from trials 0..N-1, scored on trials {TEST_FROM}+\n"
            f"controls and F1: {Path(args.dev).name} (run {dev.run_id.iloc[0]}), harmful at min_drop {MIN_DROP}\n\n"
            + summary.round(3).to_string(index=False))
    (out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
