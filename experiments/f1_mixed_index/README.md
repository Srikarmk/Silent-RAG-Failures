# Why does replacing the whole index do less damage than 90%? (#71)

Dev only. NFCorpus, nothing that touches the frozen held-out run.

At severity 1.0 every F1 partner does less damage than at 0.9 (notebook 08, progress update 2).
On all 323 test questions, 10 seeds:

| Replacement model | Drop at 0.9 | Drop at 1.0 |
|---|---|---|
| all-MiniLM-L6-v2 | 0.060 | 0.035 |
| all-MiniLM-L12-v2 | 0.140 | 0.101 |
| bge-small-en-v1.5 | 0.196 | 0.187 |
| gte-small | 0.200 | 0.177 |

**The hypothesis (#71):** below 100% the index mixes two vector spaces, and one subset of rows
outranks the other whatever their relevance. At 100% the index is internally consistent again.

It makes two predictions, and either could have come out the other way:
1. **Top 10 composition.** If one space outranks the other, the share of a question's top 10
   that comes from replaced rows is far from the share of the index that was replaced.
2. **Who is hurt.** If the rows left in the baseline space win, then at 90% a question whose
   relevant documents were all replaced loses much more than one whose relevant documents were
   all kept. At 100% nothing is left in the baseline space to outrank them, so the replaced
   questions should recover some of what they lost.

## Reproduce

From the repository root:

```bash
python experiments/f1_mixed_index/analyze.py
```

The F1 grid of `experiments/analysis_f1/analysis_f1.yaml` (four replacement models, severity
0.1 to 1.0, seeds 0 to 9), every test question, the injector applied with the raw seed as
`eval.all_test_questions` does. Runs in under a minute with the embedding cache warm. Writes
`summary.txt`, `top10_composition.csv`, `drop_by_relevant_replaced.csv` and the per-question
table to `results/f1_mixed_index/`.

## Findings

**Supported, on both predictions.**

**1. The rows left in the baseline space take over the top 10.** Share of the top 10 from
replaced rows, against the share of the index replaced:

| Replaced | all-MiniLM-L6 | all-MiniLM-L12 | bge-small | gte-small |
|---|---|---|---|---|
| 50% | 17% | 5% | 2.5% | 1.0% |
| 90% | 60% | 33% | 12% | 7% |
| 100% | 100% | 100% | 100% | 100% |

With 90% of the index on another model, 7–60% of what a question retrieves comes from that 90%.
The 10% still in the question's own vector space scores higher against it, relevant or not. The
further the replacement model is from the baseline (mean cosine 0.61 for L6, 0.16 for gte), the
stronger the pull.

**2. The damage falls on the questions whose relevant documents moved, and eases at 100%.**
Mean nDCG@10 drop, by where a question's relevant documents ended up:

| Model, severity | All relevant kept | Some replaced | All relevant replaced |
|---|---|---|---|
| L6, 0.9 | −0.088 | 0.053 | 0.079 |
| L6, 1.0 | | | 0.035 |
| L12, 0.9 | −0.108 | 0.132 | 0.163 |
| L12, 1.0 | | | 0.101 |
| bge, 0.9 | −0.108 | 0.191 | 0.215 |
| bge, 1.0 | | | 0.187 |
| gte, 0.9 | −0.108 | 0.195 | 0.218 |
| gte, 1.0 | | | 0.177 |

- At 90%, a question whose relevant documents all stayed in the baseline space does *better*
  than on the clean index (a negative drop), because its competitors moved out of its way. Only
  25 question-seed pairs fall in that group at 90% (216 at 50%, with the same sign), so it is
  small, but the sign holds at every severity and for every model.
- A question whose relevant documents were all replaced loses 0.08–0.22 at 90%: the unreplaced
  rows outrank its relevant ones. At 100% those rows are gone and the loss shrinks for all four
  models (e.g. L12 0.163 to 0.101).
- So the dip at 1.0 is a real recovery. At 100% every document is in the same (wrong) space, and
  ranking within one space keeps more of the relevance order than ranking across two.

**What it means for monitoring.** A partial upgrade is worse than a finished one, and its damage
is uneven: some questions get better while others lose most of their relevant documents. A
monitor that averages over a window sees the net effect, which at 90% hides losses of 0.2 behind
gains of 0.1.
