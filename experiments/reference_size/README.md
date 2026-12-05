# Does a larger reference window narrow per-deployment false alarms? (#96)

Dev only. NFCorpus, nothing that touches the frozen held-out run.

A threshold pooled over other deployments' clean windows averages about 5% false alarms, but it
reaches 20–80% on some deployments (#91). Each deployment fits its checks on its own reference
window of 100 questions, so an unlucky reference moves every score. #110 fixed most of that with a
burn-in shift. This tests #96's other option: fit the reference on more questions.

## Reproduce

From the repository root:

```bash
python experiments/reference_size/run.py
python experiments/reference_size/analyze.py
```

`run.py` writes `results/reference_size/scores.parquet`; `analyze.py` writes `summary.txt` and
`summary.csv` next to it.

## Setup

- **Questions.** NFCorpus's test split has 323 questions, too few for a 400-question reference plus
  windows of 100, so this uses the train split (2,590 questions), as `silent-rag-monitor demo` does.
- **Deployments.** 20 seeds. Each seed permutes the questions once. Its references are nested: the
  first 100, 200 and 400 questions of that permutation.
- **Scored windows.** 100 questions each, drawn from the questions after the first 400, so every
  reference size scores exactly the same windows. Per seed: 40 clean windows, and 20 F1 windows each
  for bge-small and all-MiniLM-L6 at 50% of the index. A window is harmful at p < 0.05 and a drop
  of at least 0.02 (paired bootstrap, as the runner does). 755 of 800 F1 windows are harmful, mean
  drop 0.055.
- **Checks.** The 11 score detectors (KS, PSI and QPP on the retrieval scores).
- **Pooled threshold.** For each seed, the 95th percentile of the other 19 seeds' clean windows.
- **Burn-in shift** (#110). The pooled threshold moved to the seed's own level: the median of its
  first 10 clean windows plus the other seeds' 95th-percentile distance from their own burn-in
  medians. Its false alarms are scored on the other 30 clean windows.

## Findings

**A 200-question reference cuts the worst deployment's false alarms about as much as the burn-in
shift does, and catches more of F1.**

Pooled threshold, by reference size:

| Check | Worst seed, clean: 100 / 200 / 400 | Mean, clean | F1 caught: 100 / 200 / 400 | Between-seed share of clean variance |
|---|---|---|---|---|
| `qpp_max` | 52% / 25% / 18% | 5–6% | 50% / 62% / 70% | 54% / 31% / 20% |
| `psi_mean10` | 60% / 12% / 12% | 5–6% | 24% / 43% / 52% | 33% / 8% / 5% |
| `ks_top1` | 52% / 18% / 35% | 5–6% | 32% / 47% / 50% | 33% / 11% / 11% |
| `ks_mean10` | 28% / 15% / 15% | 5% | 44% / 61% / 71% | 25% / 9% / 4% |
| `psi_top1` | 32% / 18% / 28% | 5% | 16% / 26% / 24% | 19% / 8% / 8% |
| `ks_gap` | 30% / 18% / 15% | 5% | 6% / 6% / 7% | 27% / 7% / 6% |
| `psi_gap` | 32% / 18% / 20% | 5–6% | 7% / 5% / 5% | 30% / 9% / 6% |
| `qpp_gap` | 38% / 28% / 25% | 5–6% | 3% / 3% / 4% | 36% / 22% / 22% |
| `qpp_nqc` | 25% / 30% / 30% | 5–6% | 8% / 12% / 10% | 45% / 21% / 20% |
| `ks_std10` | 12% / 18% / 28% | 4–5% | 6% / 9% / 7% | 14% / 14% / 12% |
| `psi_std10` | 28% / 18% / 15% | 5–6% | 5% / 5% / 6% | 18% / 13% / 11% |

- **Going from 100 to 200 questions does most of the work.** The share of clean-score variance that
  sits between deployments falls for 10 of 11 checks (e.g. `qpp_max` 54% to 31%). For the three
  checks with the worst deployments at 100 (`qpp_max`, `psi_mean10`, `ks_top1`), the worst drops
  from 52–60% to 12–25%. Two checks get slightly worse (`qpp_nqc`, `ks_std10`). Doubling again to 400 helps `qpp_max` and the mean-score
  checks a little more, and does nothing clear for the rest.
- **The checks that catch F1 catch more of it.** `qpp_max` goes from 50% to 62% of harmful F1
  windows, `psi_mean10` from 24% to 43%, `ks_top1` from 32% to 47%, at the same 5% mean false
  alarms. A steadier reference lets the pooled threshold sit lower.
- **The worst seed is noisy.** With 40 windows per seed and every seed truly at 5%, the worst of
  20 seeds would still show about 12.5% (10–15%) by chance. So once a check is near 15–20%, the
  differences between 200 and 400 (e.g. `ks_top1` 18% to 35%) are within what one unlucky seed
  can do. The drops from 100 to 200 for `qpp_max` (52% to 25%) and `psi_mean10` (60% to 12%) are
  far outside it.

**Combined with the burn-in shift, a bigger reference adds little on false alarms, but still adds
detection for the KS and PSI checks.** With the shift:

| Check | Worst seed, clean: 100 / 200 / 400 | F1 caught: 100 / 200 / 400 |
|---|---|---|
| `qpp_max` | 20% / 20% / 20% | 75% / 75% / 75% |
| `ks_mean10` | 23% / 17% / 17% | 50% / 63% / 68% |
| `ks_top1` | 27% / 20% / 17% | 38% / 51% / 54% |
| `psi_mean10` | 13% / 17% / 20% | 31% / 45% / 47% |
| `psi_top1` | 30% / 20% / 13% | 15% / 28% / 26% |

(All 11 checks in `summary.txt`. Mean clean false alarms are 5–6% for every check and size.)

- The QPP checks score the reference mean minus the window mean, so the shift re-centres them
  exactly and the reference size stops mattering: `qpp_max` catches 75% of F1 at every size.
- The KS and PSI checks compare distributions, and a 100-question reference is a noisy
  distribution even after the shift. For them, 200 questions add 13–14 points of F1 detection.

**For a deployment:** fit the reference on at least 200 questions, then apply the burn-in shift.
The bigger reference costs only 100 more questions of normal traffic before monitoring starts; the
burn-in costs 10 windows (1,000 questions). If you can only do one, the bigger reference is the
cheaper fix, and the shift does more for `qpp_max`, the best single check.

## Caveats

- One dataset (NFCorpus train), one retriever, F1 at one severity. The held-out sets weren't used.
- Worst-seed rates are over 40 windows (30 with the shift), so they move in steps of 2.5 (3.3)
  points.
