# Final report: updates after the freeze (#33)

LaTeX to paste into the Overleaf report. Each block says which passage of the current draft it replaces or follows. Everything here is dev only (NFCorpus) and ran after the held-out freeze, so none of it changes the held-out tables.

## 1. Results, "How Much Damage Each Failure Does" (#71)

Replace the last two sentences of the first paragraph ("For every partner the drop at full replacement was smaller than at $s = 0.9$. Our hypothesis is that ...") with:

```latex
For every partner the drop at full replacement was smaller than at $s = 0.9$, because a mixed index lets one set of vectors outrank the other regardless of relevance. At $s = 0.9$ the 10\% of rows still on the baseline model score higher against the questions, so they fill the top 10: only 7\% (gte-small) to 60\% (all-MiniLM-L6) of what a question retrieved came from the replaced 90\%. A question whose relevant documents were all replaced lost 0.08--0.22 nDCG@10, while one whose relevant documents all stayed gained 0.09--0.11, because its competitors moved out of the way. At $s = 1.0$ no baseline rows remain to outrank the replaced ones, and the loss for those questions shrank for every partner (all-MiniLM-L12: 0.163 to 0.101). A window average nets these losses against the gains, so a partial upgrade does more harm to some questions than its mean drop shows.
```

The #93 step (all-MiniLM-L6, 0.7 to 0.9) is already in this paragraph and needs no change.

## 2. Methods, "Detectors" (#20, #97)

Replace "Maximum mean discrepancy \cite{gretton2012mmd} is still in progress." with:

```latex
A maximum mean discrepancy test \cite{gretton2012mmd} on query and document embeddings was added to the benchmark after the held-out run was frozen, so it does not appear in our results.
```

## 3. Results, "False Alarms" (#96, #110)

Add after the paragraph ending "so a seed's false-alarm rate is mostly a property of its reference window.":

```latex
After the freeze we tested two fixes on NFCorpus. The first shifts the pooled threshold to each deployment's own level: after fitting the reference, score 10 more clean windows and set the threshold to their median plus the pooled 95th-percentile distance from the median. On 10 seeds this cut the worst seed's clean false alarms from 13--80\% to 10--23\% across the eleven score detectors, kept the mean near 5\%, and raised F1 detection by up to 11 points (\code{qpp\_max} 75\% to 86\%), at the cost of 0--9 points more alarms on harmless controls. The burn-in has to be clean: a failure already under way during it raises the deployment's level and hides itself. The second fix fits the reference on more questions. On 20 seeds of NFCorpus's training split, a 200-question reference instead of 100 cut the worst seed's false alarms from 52\% to 25\% for \code{qpp\_max} and from 60\% to 12\% for \code{psi\_mean10}, and raised F1 detection at $s = 0.5$ from 50\% to 62\% and from 24\% to 43\%. With both fixes, the QPP detectors no longer depended on the reference size, while the KS and PSI detectors still caught 13--14 points more F1 with the larger reference. Even a perfect threshold would show about 12.5\% false alarms on the worst of 20 seeds over 40 windows by chance, so worst-seed rates near 15--20\% are as low as this design can resolve.
```

## 4. Discussion, "What a Team Running RAG Should Do", item 4 (#96, #110)

Replace the item with:

```latex
    \item \textbf{Fit the reference on at least 200 queries, then calibrate each deployment on its own first clean windows.}
    Across our ten reference windows, one pooled threshold gave false-alarm rates from 0\% to 75\%. Doubling the reference window and shifting the threshold to each deployment's level over 10 clean windows brought the worst deployment close to what chance alone produces. Refit both after any intended change to the model or the index.
```

## 5. Limitations

Add at the end of the paragraph (and see item 10):

```latex
The burn-in shift and the larger reference window were tested on NFCorpus only, after the freeze, and not on the held-out datasets.
```

## 6. Conclusion (#34)

Replace "and a fresh clone installed from the pinned package versions passes all 607 tests and reproduces the development result on a smoke run." with:

```latex
and a fresh clone with no cached models or data passes all 932 tests and reproduces the smoke result exactly (an nDCG@10 drop of 0.061) on Linux, macOS and Windows, with Python 3.10 to 3.14.
```

## 7. Results, "An Agent's Search Count as a Signal" (#35)

The pilot was rerun from the committed script (`experiments/agentic_pilot/`). Replace the paragraph with:

```latex
As a stretch goal we tested whether an agentic retriever's number of searches per question signals damage. On NFCorpus, a local model (Qwen3 30B-A3B) saw each question's top 5 documents and could rewrite the query and search again, up to three times. On a clean index it used 1.45 searches per question, and a question's search count correlated $-0.45$ with its first-search nDCG@10. The effect pointed the right way: +0.13 searches per question on F1 bge-small at $s = 0.5$ (95\% CI +0.07 to +0.19), $-0.10$ on the bge-small swap that improves retrieval, and +0.02 on the topic shift (CI $-0.11$ to +0.14). Only one question in ten changed its count, so the signal was too small to compete with the free score detectors.
```

## 8. Results, new subsection after "False Alarms" (#11)

```latex
\subsection{Stale Copies Left in the Index (Post-freeze)}

After the freeze we added the second half of F2: a document is updated, but its old version stays in the index. HoH \cite{ouyang2025hoh} has real outdated and updated passages, but for its own Wikipedia questions, so we made stale copies of NFCorpus's relevant documents with fixed edits: years moved back five, other numbers doubled, and direction words swapped (increased and decreased, higher and lower). The model could not tell the copies apart, and the stale copy ranked above the current document about half the time. A stale copy for 30\% of the relevant documents cost 0.037 nDCG@10 and made every window harmful; a copy for all 2,929 editable documents cost 0.098, six times the damage of off-topic distractors at 90\% of the corpus. The gap between the first and second score caught it best (\code{qpp\_gap} AUROC 0.92, \code{ks\_gap} 0.87), because a near copy of the top document closes that gap. \code{qpp\_max} reached 0.63, and \code{re\_embed} saw nothing, since every row is the correct embedding of its text. Real stale versions differ more from their updates than these copies, so the gap AUROCs are an upper bound.
```

## 9. Discussion, item 5 (#11)

Replace the item's heading with:

```latex
    \item \textbf{Check content entering the index separately, and remove old versions when documents are updated.}
```

and add at the end of the item: "Stale copies left beside their updates did six times the damage of off-topic additions on NFCorpus, and only the score-gap detectors saw them."

## 10. Limitations

Add: "Stale copies were made by fixed edits rather than real document versions, and were tested on NFCorpus only."
