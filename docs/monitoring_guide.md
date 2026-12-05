# Monitoring retrieval quality without labels

A practical guide for teams running RAG: what to watch, which check catches which failure, where to set the alarm, and what each check costs. Short on purpose.

> **Draft (#32).** Each section has an owner, following the split in #32. Numbers marked *dev* are from NFCorpus (or MLDR for F3); the rest are held-out results on SciFact and FiQA from the final run (#29).

## In short

*Draft (Srikar), edit freely.*

- **Watch the top retrieval score (`qpp_max`) all the time.** It is free, and on the held-out sets it caught a half-finished embedding upgrade with an AUROC of 0.92–0.96.
- **Pair it with a KS or PSI test on the same scores.** `qpp_max` only alarms when scores fall. The KS test caught every harmful window of an index built partly without normalization, which `qpp_max` ranked backwards.
- **Run the re-embedding check after every re-indexing job, not continuously.** It catches a stalled upgrade from 10% of the index, but it fires on every model change, good or bad.
- **Treat any drift alarm as "something changed",** and confirm it with a relevance check before acting.
- **Calibrate thresholds on several normal periods,** and refit them after any intended change to the model or the index.
- **Validate content before it enters the index.** No score-based check saw off-topic documents.

**Limitations.** Read every number in this guide with these in mind:
- **Three small public datasets.** We tuned on NFCorpus and tested on SciFact and FiQA: 3.6k to 57k documents, all English, all short (abstracts and forum posts; F3 used MLDR). A production index can behave differently.
- **Injected failures, not real incidents.** We simulated each failure at fixed severities. Real ones can be messier or combine.
- **One setup.** One retriever model, windows of 100 queries, top 10 results. Thresholds and raw scores don't carry over to another model, index or window size, so each team has to calibrate on its own traffic.
- **False alarms are real and uneven.** Thresholds set for 5% false alarms on other seeds gave 5–10% on average on NFCorpus, but `qpp_max` gave 25% on SciFact, up to 75% on an unlucky seed, and every check alarmed on some harmless changes.
- **Gaps.** Questions outside the corpus (F4) weren't tested, and no cheap check catches off-topic documents (F2).

## The failures, and the changes that aren't failures

*Draft (Srikar) for Shane's section, edit or replace freely.*

Each failure is an operational accident, not an attack, and we set its severity as the share of the index (or traffic) it affects. Damage is the drop in nDCG@10 from the clean system on the same queries: NFCorpus (*dev*), then SciFact / FiQA (held out, #29).

- **F1, partial embedding-model upgrade.** A job re-embeds the documents with a newer model and stops partway, so part of the index no longer matches the model that encodes questions. With half the index on bge-small the drop is 0.080 (*dev*), then 0.225 / 0.137. On NFCorpus that means 1 in 5 queries that had a relevant document in their top 3 lose it. A similar replacement model (all-MiniLM) hurts less: 0.043, then 0.180 / 0.079.
- **F2, off-topic documents added.** Unrelated passages (ArguAna) get loaded into the collection. They rarely reach the top 10. Adding 90% of the corpus cost 0.016 on NFCorpus (*dev*), and the 5–15% we could add on the held-out sets did no measurable harm.
- **F3, chunking change.** Long documents get re-indexed as chunks, each document scored by its best chunk. On MLDR's long articles it cost 0.04, 0.12, 0.20 and 0.32 at 10, 30, 50 and 90% (*dev*). On NFCorpus's short abstracts, re-chunking moved nDCG@10 by at most 0.01.
- **F4, questions outside the corpus.** Not tested, because there is no ground truth for them (see "What we didn't test").
- **F5, configuration mismatch.** New documents arrive through a second pipeline that skips the model's normalization step. Their vectors are longer, so they outrank everything. It did the most damage at the smallest dose: with 10% of documents affected, 0.200 (*dev*), then 0.450 / 0.317. The damage shrinks as more documents are affected, because unnormalized vectors start competing with each other. The question-side variant, CLS pooling instead of mean pooling, cost only 0.025 (*dev*).

**Changes that aren't failures.** These look big to a monitor but don't make retrieval worse. Each one is the harmless twin of a failure, so it tests whether a check measures damage or only change:
- **Mixed truncation:** re-embedding some documents with 512 tokens instead of 256 (within ±0.004). Some vectors no longer match the rest, as in F1, but retrieval is unaffected. A check that alarms here can't tell a partial upgrade from harmless re-embedding.
- **Full model switch:** documents and questions moved to a new model together, which improved retrieval (+0.025 / +0.052 *dev*, +0.113 / +0.156 SciFact, +0.010 / +0.020 FiQA). This is F1 finished properly, so it tests whether a check can tell a broken migration from a completed one.
- **Topic shift:** users start asking about different topics, with no change to the index. Scores move because the questions changed, so it tests whether a check confuses a change in traffic with a change in the system.
- **Questions without normalization:** this scales each question's scores without changing the ranking. It is the question-side twin of F5, so it tests whether a check reacts to the score scale or to the ranking.

A monitor that fires on these pages someone after a planned upgrade that made search better. Teams learn to ignore it, and then it misses the real failure. Every alarm on them counts as a false alarm in this guide.

## Which check catches which failure

*Draft (Srikar), edit freely.*

AUROC of harmful windows against clean and harmless-control windows, at `min_drop` 0.02. F1 and F5 are the held-out range over SciFact and FiQA (#29). F2 and F3 are dev only: F2 did no measurable harm on the held-out sets, and F3 runs on MLDR. The last column is the share of full-model-switch windows that alarm (switch to bge-small / to all-MiniLM, held out). Both switches improve retrieval, so every one of those alarms is false.

| Check | F1 partial upgrade | F2 off-topic docs (*dev*) | F3 chunking (*dev, MLDR*) | F5 missing normalization | Alarms on a full model switch |
|---|---|---|---|---|---|
| `qpp_max` | **0.92–0.96** | 0.44 | **0.90** | 0.10–0.14 (backwards) | 0% / 13–23% |
| `ks_top1` | 0.61–0.65 | 0.32 | **0.86** | **1.00** | 100% / 9–30% |
| `psi_mean10` | 0.62–0.65 | 0.35 | 0.73 | **0.97** | 100% / 27–28% |
| `combined_scores` | **0.85–0.93** | missed | not run | 0.15–0.16 (backwards) | 0% / 23–33% |
| `canary` | **0.83–0.90** | caught* | not run | **0.88–0.93** | 100% / 100% |
| `re_embed` | **0.83–0.89** | 0.22 | 0.50 | 0.29 | 100% / 100% |
| Retrieved-docs classifier | 0.10–0.45 | 0.41 | 0.55 | **0.84–0.89** | 100% / 100% |

\*`canary` caught every harmful F2 window on NFCorpus (#98), but that AUROC was against clean windows only, so it isn't comparable with this table.

Each AUROC pools every severity, from 10% to 90% of the index affected, so a check that only catches the worst cases still scores well. The share of harmful windows caught at each severity, held out (range over SciFact and FiQA and both replacement models, thresholds at 5% clean false alarms, #104):

| Check | F1 at 10% | 30% | 50% | 70–90% | F5 at every severity (10–90%) |
|---|---|---|---|---|---|
| `qpp_max` | 27–33% | 48–64% | 97–100% | 100% | 0% |
| `ks_top1` | 8–14% | 29–52% | 88–98% | 100% | 100% |
| `psi_mean10` | 16–28% | 34–43% | 41–92% | 100% | 100% |
| `re_embed`, `canary` | 100% | 100% | 100% | 100% | `canary` 100%, `re_embed` 0% |

So the score checks catch a stalled upgrade reliably once half the index is affected, and a third of the time or less at 10%. `re_embed` and `canary` catch it from 10%, at the cost of alarming on every model change. F5 does the most damage at its lowest severity, and the checks that catch it catch every harmful window at every severity.

What the table says:
- No single check covers every failure. `qpp_max` and a KS test together catch F1, F3 and F5.
- The checks that compare vectors or results (`re_embed`, `canary`, the classifiers) alarm on every model change, so they confirm a migration and shouldn't page anyone on their own.
- Nothing cheap catches F2, and on the held-out sets F2 did no measurable harm at the severities we could test.

## Score detectors, QPP, canaries, LLM judge, and the PSI rule

*Owner: Alekhya.*

**Score detectors** (#19). KS and PSI compare a window's per-query score features against a reference window: the top score, the gap between the top two, and the mean and spread of the top 10.
- On F1, the top-score and top-10-mean features reach AUROC 0.67–0.74 (*dev*) and 0.59–0.67 held out.
- On F5 every feature is near perfect held out: 0.97–1.00 for the top score and top-10 mean, 0.89–1.00 for the gap and spread, because unnormalized vectors change the shape of the score distribution.
- The gap and spread features stay near or below chance on F1 (0.30–0.54 held out).
- Features that ignore both the level and the spread of the scores (the gap, or the top score minus the top-10 mean, divided by the spread) stop the false alarms on a full model switch (2–8%, *dev*), but lose F1 too (0.46–0.61, *dev*, #94). Removing the level alone isn't enough: the top score minus the top-10 mean still alarms on every switch to bge-small. What a score check sees of a partial upgrade is the change of scale itself, so no score feature can tell it apart from a finished upgrade.

**QPP** (#22). `qpp_max` (the drop in the mean top-1 score) is the best cheap detector of F1 (0.85 *dev*, 0.92–0.96 held out) and of F3 (0.90 *dev*). `qpp_nqc` and `qpp_gap` are weaker on F1: 0.52–0.76 held out. All three are one-sided: they alarm only when retrieval looks less confident, so all three are backwards on F5 (0.04–0.15 held out), which raises scores. Pair them with a two-sided KS test.

**Canaries** (#24, #98). A fixed set of 100 questions from the training split is re-run on every check, and the score is how far their top-10 results moved.
- They catch every harmful F1 window from 10% of the index, and every harmful F5 window at every severity (AUROC 0.88–0.93), with no false alarms on clean traffic.
- They react to every change to the index, so they alarm on 100% of full model switches and mixed-truncation windows. Read an alarm as "the results moved", not as damage.
- They can't see changes in what users ask, by construction (0% alarms on the topic shift). Ours are also embedded once with the clean model, so they miss question-side changes (0% on questions without normalization). In production, send the canaries through the live question encoder so they cover it.
- 100 canaries cost 8 ms a check on NFCorpus, 12 ms on SciFact and 145 ms on FiQA. On NFCorpus, 25 to 200 canaries alarmed on exactly the same windows; 100 is for damage confined to a small part of the corpus (#98).

**LLM judge** (#26). A local model judges whether each of the top 5 documents answers the question, for 100 questions per window. It separates F1 from clean windows at AUROC 0.90–1.00 (*dev*). At 0.63 s per pair, uncached, a window takes about 5 minutes, which is why we use it only as a second stage (see "Combining checks").

**The PSI > 0.25 rule** (#31, #99). With windows of 100 queries it is both too jumpy and too slow.
- **Too jumpy:** for two samples of 100 drawn from the same distribution, PSI exceeds 0.25 in 22% of pairs, and 22–32% of our clean windows crossed it (*dev*). Harmless changes cross it more often: 53–77% of windows when half the traffic shifts toward one topic.
- **Too slow:** the median window only passes 0.25 once the nDCG@10 drop reaches 0.04–0.07, when most windows are already harmful. The gap and spread features don't cross it until nearly the whole index is replaced, and off-topic documents (F2) don't move any feature.
- A threshold set from clean windows at the same window size sits at 0.35–0.40 here (#23). Use one like that, on the top score or the top-10 mean, and read an alarm as "the scores changed".

## Embedding detectors, ground truth, baseline

*Owner: Jenna.*

**Retrieval baseline** (#5)

We use one fixed baseline to measure retrieval degradation:

- Model: `multi-qa-MiniLM-L6-cos-v1`, pinned to a specific revision
- Input: title + text, truncated at 256 tokens, no chunking
- Retrieval: exact cosine similarity, top 10

On NFCorpus, clean nDCG@10 is **0.292** (95% CI: 0.259–0.325). Using 256 instead of 512 tokens made no significant difference across our three datasets (#50).

We use windows of 100 queries and compare each window against a clean reference. The goal is to evaluate monitoring methods, not optimize retrieval performance.

**Ground truth**

A window is considered harmful when:

- The nDCG@10 drop is statistically significant (paired bootstrap, p < 0.05)
- The drop is at least `min_drop`

This requires relevance labels, which are only used for evaluation. Our detectors do not have access to these labels.

**Domain classifiers** (#21)

We tested two classifiers to identify changes in queries and retrieved documents.

The main finding is that **detecting a change does not mean detecting degradation**.

The classifiers use cross-validated AUROC to measure how different the current window is from the reference. We then evaluate whether those scores can separate harmful and harmless windows.

| Retrieved-document classifier (AUROC) | Clean only | Including controls |
|---|---:|---:|
| F1 MiniLM | 0.97 | 0.63 |
| F1 bge-small | 0.61 | 0.34 |
| F2 distractors | 0.95 | 0.41 |

*Development results, `min_drop = 0.02` (#79).*

Performance drops when harmless changes are included. The document classifier also triggers on 100% of full model swaps, even though they do not hurt retrieval (*dev*, #79).

The query classifier does not detect F1 or F2 because those failures do not change the queries.

**Recommendation:** Use the document classifier to flag changes that need further checks, not as a quality alarm by itself. The query classifier is more useful for checking whether user traffic has shifted.

**Choosing `min_drop`** (#52)

We use `min_drop = 0.02` for the main evaluation, with `0.01` as a sensitivity check for F2. This is now set in both the dev and final configs (#88).

At 0.02, none of the negative-control windows were labelled harmful in the development run. But this does not prove equivalence within a defined margin. That requires a separate equivalence test.

**Exploratory equivalence check** (#16)

We ran a seed-level equivalence check on the negative controls with a ±0.02 margin. The margin is separate from `min_drop`: `min_drop` decides which windows are labelled harmful, while the margin asks whether a control's change in nDCG@10 is close enough to zero to call equivalent.

- Mixed truncation: equivalent at all three severities
- Full model swaps: not worse than clean, with improved nDCG@10
- Query topic shift: not tested, since its damage is zero by construction

We use ±0.02 as an exploratory equivalence margin. It was selected after observing the development results, so these findings should not be treated as confirmatory evidence (#16, #60)

The main trade-off is F2. Its damage is real but small. At `min_drop = 0.02`, only 0%, 5%, and 24% of F2 windows are labelled harmful at severities 0.1, 0.5, and 0.9. At 0.01, those rates increase to 0%, 66%, and 80% (*dev*, #52).

A higher threshold can also make AUROC look better by excluding harder cases. We should always report the number of harmful windows alongside detector performance.

Finally, our 100-query window detected a drop of around 0.06 in 80% of trials under the 25% churn setup (#50). This is specific to that experiment, but it shows why detecting smaller drops remains difficult.

Interpreting severity and earliness (#16)

Higher severity does not always mean greater retrieval damage. One F1 MiniLM-L6 severity step remains inconclusive (#93), and F5 index normalization shows a nonmonotonic damage pattern (#101).

For nonmonotonic failures, detection rates should be reported at individual severity levels rather than relying on earliness alone.

## The re-embedding check

*Owner: Srikar.*

`re_embed` re-encodes a sample of the index's documents with the model the system is supposed to be running, and measures how far the stored vectors are from the fresh ones.

- **It catches a mixed embedding model almost perfectly.** On F1 (part of the index embedded with a different model) its AUROC is 1.00 against clean windows, at every partner model (*dev*, #79).
- **It fires on harmless model changes too.** A full swap to another model, or re-embedding at a longer `max_seq_length`, changes every vector without hurting retrieval. re_embed alarms on 100% of those windows (*dev*, #79). It detects *change*, not *damage*.
- **It is blind to failures where every vector is right for its text.** On F3 (part of a chunked index falling back to one vector per document) it scores AUROC 0.50: every row is the correct embedding of its own text, so there's nothing to find. That's true even though F3 costs up to 0.32 nDCG@10 (*dev, MLDR*, #82). Distractor documents (F2) are the same: AUROC 0.50.
- **It's the most expensive cheap check:** about 3 s per check for a 200-document sample, about 3,000× a KS test (*dev*, #27).
- **Held out, the same picture** (SciFact / FiQA, #29). Against clean and control windows its F1 AUROC is 0.87 / 0.89 (bge-small) and 0.83 / 0.84 (all-MiniLM), and it catches every harmful F1 window from 10% of the index. It has no false alarms on clean windows, but alarms on 99–100% of full-swap and mixed-truncation windows. It misses F5, an index built partly without normalization (AUROC 0.29): those vectors point the right way and are only too long.

**When to use it:** as the check to run after an embedding-model change or a re-indexing job, to confirm every document was re-embedded. Don't use it as a quality alarm. A monitor built on it alone pages someone after every planned model upgrade, and misses failures that aren't about embeddings.

## Combining checks and two-stage monitoring

*Owner: Srikar.*

**Combining the cheap checks** (#75, #80). `combined_scores` is a logistic regression over the 11 score-based detectors (KS, PSI and QPP on the retrieval scores), trained on dev windows that include the negative controls, so it learns damage rather than change. The weights come from NFCorpus only. We applied them unchanged to SciFact and FiQA (below), where they still worked on F1, so the weights transfer across these datasets. The alarm threshold doesn't: raw scores sit at different levels on each dataset, so each one needs its own threshold from its own clean windows.

- It beats the best single cheap detector by about 0.04 AUROC on F1 (0.90 against 0.86 for `qpp_max`, *dev*), and costs 6 ms a check.
- It still fires on harmless changes: 13–26% false alarms on clean and control windows, depending on the threshold. Like every score detector, it misses F2.
- **Held out, without refitting** (#29): F1 AUROC 0.85–0.86 on SciFact and 0.93 on FiQA. It inherits `qpp_max`'s direction, so it is backwards on F5 (AUROC 0.15–0.16) and catches none of its harmful windows. Its clean false alarms, with thresholds set on other seeds, are 25% on SciFact (worst seed 75%) and 10% on FiQA (worst seed 30%).

**Two-stage monitoring** (#74). Run the cheap check on every window. Only when it fires, ask an LLM judge whether the retrieved documents are actually relevant. A drift alarm says something changed; the judge says whether retrieval got worse.

- **The rule we use.** Both thresholds are set on clean windows only, no labels:
  - stage 1 (`combined_scores`) at 20% clean false alarms; looser than it would be alone, because stage 2 removes most of its false alarms
  - the judge at 10% clean false alarms (0.742 on NFCorpus)
- **What it buys** (*dev*, test seeds 7–9):

  | Monitor | Catches harmful windows | False alarms |
  |---|---|---|
  | `combined_scores` alone | 39% | 13.3% |
  | `combined_scores` → judge | **54%** | **5.2%** |

  No false alarms on clean windows. Most of the rest (11 of 14) are on query-topic shifts, where an absolute-quality judge reads harder questions as worse retrieval. The other 3 are on a full model swap and on mixed truncation.
- **The judge needs a big enough sample.** With 10 queries × top 5 documents per window it was too noisy (AUROC 0.74 on F1). With 100 × 5 it separates F1 from clean at 0.90–0.99 (*dev*).
- **Cost.** The judge runs on about a third of windows, so the pair costs about a third of judging every window. On our machine with a free local model (qwen3:30b-a3b) that's about 107 s per window if nothing is cached (*dev*, #27). In practice the same question-document pairs repeat, so a cache cuts that a lot.
- **What it doesn't fix.** Small damage (F1 at 10% of the index) and distractor documents (F2) stay mostly undetected. The judge averages over too many pairs to see a few displaced documents.
- **Not in the held-out run.** Each flagged window needs 500 judge calls with nothing cached, so two-stage monitoring is reported on NFCorpus only. Since stage 1 is `combined_scores`, it would inherit its blind spot on F5. Pair it with a KS or PSI test on the scores, which caught every harmful F5 window at every severity on both held-out sets.

## What each check costs

*Owner: Srikar.*

Median time per check on one window of 100 queries. Apple M5 Pro, CPU, one process per seed (*dev*, #27; held out, #29). Everything here costs $0; the judge runs on a local model.

| Check | NFCorpus (*dev*) | SciFact / FiQA (held out) |
|---|---|---|
| QPP (`qpp_max`, `qpp_nqc`, `qpp_gap`), PSI | 0.25–0.30 ms | 0.20–0.26 ms |
| KS | 0.7–1.1 ms | 0.55–1.1 ms |
| `combined_scores` | 6 ms | 4.5 / 4.8 ms |
| `canary` (100 queries) | 8 ms | 12 / 145 ms |
| Domain classifier, queries / retrieved documents | 21 ms / 105 ms | 18 ms / 82–132 ms |
| `re_embed` (200 documents) | 3 s | 3.2 / 2.2 s |
| LLM judge, 100 queries × top 5 | ~315 s uncached (0.63 s per pair) | not run |
| Two-stage, `combined_scores` → judge | ~107 s uncached | not run |

`canary` grows with the corpus, because every canary query searches the whole index: 145 ms on FiQA's 57,638 documents.

Times vary with machine load: a timing run that shared the machine had p90s up to 2× the median, against within 10% here. Time on an otherwise idle machine.

## Running the benchmark

*Owner: Srikar.*

```bash
pip install -e ".[dev]"
python -m silent_rag.run --config configs/smoke.yaml        # end-to-end check, a few minutes
python -m silent_rag.run --config configs/dev.yaml          # NFCorpus
python -m silent_rag.eval.report results/dev.parquet        # tables as Markdown
```

- Adding a failure or a detector: see the README.
- To reproduce our numbers exactly, install `requirements-lock.txt` first. Newer library versions gave identical nDCG drops and p-values in our check (#34, #83).
- The held-out run only starts from a clean, tagged commit (`--final`, #81), and records the commit, machine and package versions next to its results. Ours ran from `final-v1`, one process per seed, then merged:

```bash
git checkout final-v1
python -m silent_rag.run --config configs/final.yaml --final --only-seeds 0 --out results/parts/final-s0.parquet   # and seeds 1, 2
python -m silent_rag.run --merge results/parts/final-s*.parquet --out results/final.parquet
```

  On a laptop each seed took under 2 hours of CPU time, with the three running in parallel. Keep the machine on power with the lid open: `caffeinate -i` doesn't stop sleep on battery or when the lid closes. `final.parquet` holds both datasets, so run the report on each dataset separately.

## What we didn't test

*Draft (Srikar), edit freely.*

- **Questions outside the corpus (F4, #13).** They have no relevance labels, so there is no ground truth for the damage. Out of scope.
- **Real outdated documents.** F2 uses unrelated ArguAna passages. We didn't build HoH's real outdated-versus-updated pairs (#11). On FiQA, ArguAna's size caps F2 at 15% of the corpus, and at that level it did no measurable harm.
- **One embedding model, one window size.** Every result uses multi-qa-MiniLM-L6 and 100-query windows. The held-out run has 3 seeds per dataset, so its per-seed false-alarm ranges are coarse.
- **Calibrating each deployment on its own clean windows (#96).** A threshold pooled over seeds gives about 5% false alarms on average but up to 75% on a seed with an unlucky reference window (#91). A burn-in period on each deployment's first clean windows, or a larger reference window, might narrow that. We didn't test either.
- **The LLM judge and two-stage monitoring on held-out data.** Each flagged window needs 500 uncached judge calls, so these are NFCorpus-only.
- **Questions encoded with CLS pooling.** This F5 variant did 0.025 damage on NFCorpus, below what a 100-query window detects, so it wasn't in the held-out run.
- **Maximum mean discrepancy** (#20, #97). Not merged in time for the frozen run.
- **Repeated questions in traffic.** These break the permutation tests' assumptions, and no threshold here was calibrated for them.
- **Approximate search and live traffic.** Search is exact FAISS, so any change in quality comes from the injected failure. Windows are sampled from a fixed test set, not from traffic that drifts over time.
- **An agent's search count as a signal (#35).** On NFCorpus an agentic retriever searched slightly more under F1 (+0.11 searches per question) and slightly less after a helpful swap. That effect is too small to compete with the free score checks, and it wasn't run held out.
