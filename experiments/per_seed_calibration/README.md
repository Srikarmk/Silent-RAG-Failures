# Calibrate each deployment on its own clean windows? (#96)

Dev only. NFCorpus, no SciFact or FiQA, nothing that touches the frozen held-out run.

Every seed is a deployment: it fits its detectors on its own 100-query reference window,
and 30–90% of a clean score's spread is between seeds (#91). A threshold pooled over the
other seeds gives about 5% false alarms on average but much more on some seeds (up to 75%
in #91). This tests whether a short burn-in on each deployment's own first clean windows,
after the reference is fit, fixes that.

**Rules**, all aiming at 5% false alarms on clean windows:

| Rule | A seed's threshold |
|---|---|
| pooled (#91) | 95th percentile of the other seeds' clean windows |
| burn-in quantile | 95th percentile of this seed's own first N clean windows |
| burn-in shift | this seed's burn-in median, plus the 95th percentile of the other seeds' clean scores measured from their own burn-in medians |

Burn-in shift keeps the pooled tail, which a handful of windows can't estimate, and moves
it to the seed's own level.

**Scored per seed, on the same windows for every rule and N:**
- false alarms on 40 clean windows per seed that no burn-in saw (trials 20–59 of
  `clean_windows.yaml`, run `72d1f4f29d4b`)
- false alarms on the harmless windows of the four negative controls, and the share of
  harmful F1 windows caught (four partners, all severities), from the full dev run
  (#79, run `ca7f8c33c90d`), at `min_drop` 0.02

The 11 score detectors (KS, PSI, QPP). `re_embed` and the canaries score exactly 0 on
clean windows, so their threshold is 0 under any rule.

## Reproduce

From the repository root, with `results/dev_full.parquet` (#79) in place:

```bash
python -m silent_rag.run --config experiments/per_seed_calibration/clean_windows.yaml --out results/per_seed_calibration/clean_windows.parquet
python experiments/per_seed_calibration/analyze.py
```

- The run takes about 5 minutes with the embedding cache warm: score detectors only
- Windows depend only on (seed, trial), so the clean run's first 20 trials are `dev_full`'s
  clean windows. `analyze.py` checks that they match exactly before comparing anything
- Writes `summary.txt`, `rules.csv` (every rule and N) and `per_seed.csv` into
  `results/per_seed_calibration/`

## Findings

**Burn-in shift with N = 10 narrows the worst seed without missing more damage.**

| Detector | Worst seed, clean: pooled → shift | Mean, clean: pooled → shift | F1 caught: pooled → shift | Controls: pooled → shift |
|---|---|---|---|---|
| `qpp_max` | 23% → 20% | 6% → 6% | 75% → 86% | 22% → 28% |
| `ks_top1` | 23% → 13% | 5% → 5% | 71% → 76% | 47% → 51% |
| `ks_mean10` | 13% → 13% | 4% → 5% | 75% → 79% | 45% → 46% |
| `psi_top1` | 30% → 10% | 6% → 6% | 59% → 62% | 41% → 42% |
| `psi_mean10` | 20% → 10% | 5% → 5% | 66% → 69% | 42% → 43% |
| `qpp_nqc` | 45% → 20% | 8% → 6% | 39% → 47% | 45% → 54% |
| `qpp_gap` | 80% → 18% | 10% → 7% | 25% → 26% | 36% → 37% |
| `ks_std10` | 23% → 10% | 6% → 5% | 38% → 40% | 47% → 48% |
| `psi_std10` | 28% → 18% | 6% → 5% | 30% → 34% | 38% → 43% |
| `ks_gap` | 53% → 20% | 7% → 5% | 27% → 27% | 33% → 34% |
| `psi_gap` | 38% → 23% | 7% → 6% | 24% → 25% | 34% → 35% |

(Controls: mean false alarms over the four controls' harmless windows.)

- **Why it works.** A pooled threshold is too strict on a seed whose reference window came
  out high and too loose on one whose reference came out low. Moving it to each seed's own
  level evens that out: fewer false alarms on the seeds that had the most, and more
  detection on the seeds whose threshold had been too strict
- **The cost.** False alarms on harmless *changes* rise by 0–9 points (the controls column),
  for the same reason: seeds that alarmed too little now alarm on changes too
- **N.** 10 and 20 clean windows give nearly the same result; 5 is noticeably worse
  (e.g. `ks_top1` worst seed 30% at N = 5 vs 13% at 10)
- **A burn-in quantile alone doesn't work.** 5 to 20 windows can't estimate a 95th
  percentile: mean clean false alarms of 15–21% at N = 5, and up to 15% at N = 10
- **Not every detector gains.** `qpp_max` and `ks_mean10` barely change on the worst seed
  (23% → 20%, 13% → 13%); the biggest gains are on the detectors whose pooled spread was
  widest (`qpp_gap`, `ks_gap`, `qpp_nqc`)

**Not tested:** a 200-query reference window (#96's third option). The runner uses one size
for the reference and the scored windows, so it needs a runner change, which we didn't make
after the freeze. Worst-seed rates are over 40 windows, so they move in steps of 2.5 points.

## For the monitoring guide

> **Calibrate each deployment on its own first clean windows.** A threshold set on other
> deployments' clean traffic averages about 5% false alarms but can reach 20–80% on one
> deployment, because each one fits its checks on its own reference window. After fitting
> the reference, score 10 more clean windows, and move the pooled threshold to that
> deployment's level: its median over those 10 windows, plus the pooled 95th-percentile
> distance from the median. On NFCorpus this cut the worst deployment's false alarms from
> up to 80% to at most 23% across the score checks, kept the average near 5%, and caught
> slightly more harmful windows, at the cost of a few more alarms on harmless changes. Ten
> windows alone are too few to set a threshold from scratch (up to 15% false alarms on
> average).
