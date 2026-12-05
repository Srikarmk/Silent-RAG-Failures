"""Summarize the reference-size run (#96): per-deployment false alarms under a pooled threshold.

From the repository root, after run.py:
    python experiments/reference_size/analyze.py

For each reference size and detector:
- between-seed share: how much of the clean scores' variance is between deployments (the variance
  of the seed means over the total variance). This is what a pooled threshold can't follow.
- pooled threshold per seed: the 95th percentile of the other 19 seeds' clean windows (#91).
  Clean false alarms on the seed's own 40 clean windows: mean over seeds and the worst seed.
- F1 caught: the share of each seed's harmful F1 windows over its threshold, averaged over seeds.
- burn-in shift (#110): the same, with the pooled threshold moved to each seed's level from its first
  BURN_IN clean windows (their median plus the other seeds' pooled 95th-percentile distance from their
  own burn-in medians). Clean false alarms are then scored on the remaining windows only.
- noise floor: the worst of 20 seeds when every seed's true rate is exactly 5%, by simulation.
Writes summary.txt and summary.csv next to the scores.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FALSE_ALARM = 0.05
BURN_IN = 10


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (r, det), g in df.groupby(["reference_size", "detector"]):
        clean = g[g.failure == "clean"]
        means = clean.groupby("seed").score.mean()
        between = means.var(ddof=0) / clean.score.var(ddof=0)
        per_seed = []
        for seed in sorted(clean.seed.unique()):
            t = np.quantile(clean[clean.seed != seed].score, 1 - FALSE_ALARM)
            own = clean[clean.seed == seed]
            f1 = g[(g.seed == seed) & g.failure.str.startswith("F1") & g.harmful]
            per_seed.append({"fa": (own.score > t).mean(), "caught": (f1.score > t).mean() if len(f1) else np.nan})
        p = pd.DataFrame(per_seed)
        rows.append({"reference_size": r, "detector": det, "between-seed share": between,
                     "clean, mean": p.fa.mean(), "clean, worst seed": p.fa.max(), "F1 caught": p.caught.mean()})
    return pd.DataFrame(rows)


def shifted(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (r, det), g in df.groupby(["reference_size", "detector"]):
        clean = g[g.failure == "clean"].sort_values("trial")
        burn = {s: c.score.to_numpy()[:BURN_IN] for s, c in clean.groupby("seed")}
        rest = {s: c.score.to_numpy()[BURN_IN:] for s, c in clean.groupby("seed")}
        per_seed = []
        for seed, own in burn.items():
            dist = np.concatenate([rest[o] - np.median(burn[o]) for o in burn if o != seed])
            t = np.median(own) + np.quantile(dist, 1 - FALSE_ALARM)
            f1 = g[(g.seed == seed) & g.failure.str.startswith("F1") & g.harmful]
            per_seed.append({"fa": (rest[seed] > t).mean(), "caught": (f1.score > t).mean() if len(f1) else np.nan})
        p = pd.DataFrame(per_seed)
        rows.append({"reference_size": r, "detector": det, "shift, clean mean": p.fa.mean(),
                     "shift, clean worst seed": p.fa.max(), "shift, F1 caught": p.caught.mean()})
    return pd.DataFrame(rows)


def noise_floor(n_windows: int, n_seeds: int, sims: int = 100_000) -> float:
    rng = np.random.default_rng(0)
    return float(np.median(rng.binomial(n_windows, FALSE_ALARM, (sims, n_seeds)).max(axis=1) / n_windows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", default=str(ROOT / "results" / "reference_size" / "scores.parquet"))
    args = parser.parse_args()
    path = Path(args.scores)
    df = pd.read_parquet(path)
    f1 = df[df.failure.str.startswith("F1") & (df.reference_size == df.reference_size.min())
            & (df.detector == df.detector.iloc[0])]
    s = summarize(df).merge(shifted(df), on=["reference_size", "detector"])
    s.to_csv(path.parent / "summary.csv", index=False)
    wide = s.pivot_table(index="detector", columns="reference_size",
                         values=["between-seed share", "clean, worst seed", "clean, mean", "F1 caught"])
    wide_shift = s.pivot_table(index="detector", columns="reference_size",
                               values=["shift, clean worst seed", "shift, clean mean", "shift, F1 caught"])
    n_clean, n_seeds = df[df.failure == "clean"].trial.nunique(), df.seed.nunique()
    pd.set_option("display.width", 250)
    text = (f"{df.seed.nunique()} deployments (seeds), {df[df.failure == 'clean'].trial.nunique()} clean windows each; "
            f"F1 windows: {len(f1)}, harmful: {int(f1.harmful.sum())} (mean drop {f1.ndcg_drop.mean():.3f})\n\n"
            + (100 * wide).round(0).to_string()
            + f"\n\nWith a burn-in shift on the first {BURN_IN} clean windows (false alarms on the other "
            f"{n_clean - BURN_IN}):\n\n" + (100 * wide_shift).round(0).to_string()
            + f"\n\nNoise floor, worst of {n_seeds} seeds at a true 5%: {100 * noise_floor(n_clean, n_seeds):.1f}% over "
            f"{n_clean} windows, {100 * noise_floor(n_clean - BURN_IN, n_seeds):.1f}% over {n_clean - BURN_IN}")
    (path.parent / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
