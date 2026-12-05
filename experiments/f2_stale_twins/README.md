# Outdated twins of relevant documents (#11)

Dev only. NFCorpus, no SciFact or FiQA, nothing that touches the frozen held-out run.

## Question

The failure teams describe most often in F2 is a document that gets updated while the old
version stays in the index. Both copies are about the same thing and use the same words, so
the stale one can take the current one's place in the top 10. Every row in the index is a
correct embedding of its text, so a check that re-embeds documents has nothing to find. How
much damage does this do on NFCorpus, and which of our checks see it?

## How

`F2_stale_twins` (`src/silent_rag/inject/f2_stale_twins.py`) takes the documents relevant
to any test question and makes an outdated twin of each by fixed text edits: years between
1900 and 2030 move back five years, every other standalone number is doubled (0 becomes 1),
and direction words swap with their opposite (increased and decreased, higher and lower,
more and less, positive and negative, improved and worsened, reduced and raised). Numbers
that are part of a name, such as IL-6 or COVID-19, are left alone. On NFCorpus 2,929 of the
3,128 relevant documents have something to edit; the median twin differs from its document
in 10 words. Severity is the share of those 2,929 that get a twin, so 0.5 adds 1,464 rows.
Twins get the id `stale:<doc id>`, are embedded with the clean model through the embedding
cache, and are never in the qrels, so a twin retrieved instead of the current document costs
nDCG. Each seed takes one permutation of the eligible documents, cut at the severity, so a
higher severity adds a superset.

The runner now hands each injector the dataset's qrels before `attach()`, as it already
hands it `query_pool`. Detectors still never see qrels.

We have no real outdated versions of BEIR documents. HoH (Ouyang et al., ACL 2025) has real
outdated and updated Wikipedia passages: `russwest404/HoH-QAs` on the Hub is ungated, Apache
2.0, one 29 MB Parquet file with 111,972 questions, each with its current evidence and
earlier versions. Its pairs belong to its own Wikipedia questions, though, not to any BEIR
document we run, so using it would mean building a new retrieval dataset with its own qrels
rather than adding twins to the ones we have. We left it out of this issue.

The run (`stale_twins.yaml`) adds twins at severities 0.1, 0.3, 0.5, 0.9 and 1.0, next to the
five negative controls of the held-out run (`configs/final.yaml`), so AUROC is computed
against the same harmless changes as everywhere else. It scores the eleven score detectors,
`re_embed` and `canary`, with 10 seeds, 20 windows of 100 questions per condition and
`min_drop` 0.02.

## Reproduce

From the repository root, with the embedding cache warm:

```bash
for p in 0,1 2,3 4,5 6,7 8,9; do python -m silent_rag.run --config experiments/f2_stale_twins/stale_twins.yaml --only-seeds $p --out results/f2_stale_twins/parts/s${p/,/-}.parquet & done; wait
```

```bash
python -m silent_rag.run --merge results/f2_stale_twins/parts/*.parquet --out results/f2_stale_twins/stale_twins.parquet
```

```bash
python experiments/f2_stale_twins/analyze.py
```

The five parts took about 75 minutes in parallel on one laptop, most of it in the controls
that re-embed the corpus. `analyze.py` writes `summary.txt`, `damage.csv`, `auroc.csv` and
`twins_in_top10.csv` into `results/f2_stale_twins/` (run `feffd473bfe4`).

## Findings

Stale twins hurt retrieval far more than the off-topic distractors did. A twin of every
eligible relevant document costs 0.098 nDCG@10, against 0.016 for ArguAna distractors at
90% of the corpus. From a severity of 0.3 on, every window is harmful.

| Severity | Twins added | Mean nDCG@10 drop | Harmful at 0.02 | Harmful at 0.01 | Twins in the top 10 | Questions with a twin in the top 10 |
|---|---|---|---|---|---|---|
| 0.1 | 293 | 0.014 | 4.5% | 84.5% | 0.74 | 56% |
| 0.3 | 879 | 0.037 | 100% | 100% | 1.98 | 94% |
| 0.5 | 1,464 | 0.057 | 100% | 100% | 2.88 | 99% |
| 0.9 | 2,636 | 0.091 | 100% | 100% | 4.21 | 100% |
| 1.0 | 2,929 | 0.098 | 100% | 100% | 4.46 | 100% |

The last two columns are over all 323 test questions, averaged over the twin sets of seeds
0 to 9. When a relevant document and its own twin are both in the index, the twin ranks
above it about half the time (50.1% to 51.0% at every severity). The edits barely move the
embedding, so the model can't tell the two apart and the order between them is close to a
coin toss.

AUROC of the 809 harmful twin windows against clean and harmless control windows:

| Check | AUROC |
|---|---|
| `qpp_gap` | 0.921 |
| `ks_gap` | 0.869 |
| `psi_gap` | 0.842 |
| `canary` | 0.828 |
| `qpp_nqc` | 0.677 |
| `qpp_max` | 0.630 |
| `ks_std10` | 0.474 |
| `psi_std10` | 0.466 |
| `ks_mean10` | 0.320 |
| `psi_mean10` | 0.319 |
| `re_embed` | 0.292 |
| `psi_top1` | 0.285 |
| `ks_top1` | 0.274 |

The gap between the first and second score is what gives this failure away. A near copy of
the best document scores almost the same as it, so the gap collapses. The top score and the
mean of the top 10 hardly move: `ks_top1` averages 0.122 on twin windows and 0.122 on clean
ones. Those detectors fall below 0.5 because the controls move them and the twins don't.
`re_embed` scores exactly 0 on every twin window, as it should, and falls below 0.5 for the
same reason: it fires on the full model switch controls. `canary` rises with severity (mean
score 0.07 at 0.1, 0.43 at 1.0) but the full model switches score higher (0.54 and 0.84) and
mixed truncation reaches 0.18, which is where its AUROC goes.

## Caveats

The edits are crude. Real outdated versions differ from the current one by whatever changed,
often a whole sentence or a figure, and HoH's pairs show that real updates are mostly changed
numbers. Twins here are closer to their documents than most real stale copies would be, which
favours the gap detectors: a less similar stale copy would sit further from the top result
and close the gap less. These numbers are an upper end for the gap checks on this failure,
not an estimate for a real index.

Only NFCorpus, whose relevant documents are a large share of the corpus (3,128 of 3,633).
On a corpus where relevant documents are a small share, the same severity adds far fewer
rows. Nothing here was run on the held-out sets.

## Suggested paragraph for the guide

F2, stale copies left in the index. When a document is updated and the old version is not
removed, the index holds two near copies, and the model can't tell them apart: on NFCorpus
(dev) the stale copy ranks above the current one about half the time. Giving 30% of the
relevant documents an outdated twin cost 0.037 nDCG@10 and every window was harmful; a twin
for all of them cost 0.098. Re-embedding finds nothing, because every row is correct for its
text. The score gap between the first and second result catches it best (`qpp_gap` AUROC
0.92, `ks_gap` 0.87), because a near copy of the top document closes that gap. The twins were
made by fixed edits and are closer copies than real stale documents usually are, so treat
those AUROCs as an upper end.
