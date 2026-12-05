# Does an agent search more on a damaged index? (#35)

Dev only. NFCorpus, one damage draw (seed 0), nothing that touches the frozen held-out run.

If an agent may search again when it isn't happy with what it found, its number of searches per
question could be a free signal of retrieval damage. This pilot measures whether it is.

## Reproduce

Needs [Ollama](https://ollama.com) on `localhost:11434` with `qwen3:30b-a3b` pulled (local, no API
cost). From the repository root:

```bash
for c in clean F1_bge_0.5 F1_minilm_0.5 F2_0.9 H_full_swap_bge H_topic_shift_0.9; do
  python experiments/agentic_pilot/agent_pilot.py $c
done
python experiments/agentic_pilot/summarize.py
```

Each question's result is cached in `results/agentic_pilot/agent_pilot.sqlite` by condition,
question, model and prompt version, so an interrupted run picks up where it stopped. About 1 s per
question on an M5 Pro, so a few minutes per condition with nothing else running.

## Setup

- For each of the 323 test questions, retrieve the top 5 from the (possibly damaged) index.
- The model sees the question and the five documents (first 600 characters each) and decides
  whether at least one directly addresses the question. If none does, it writes a new query, which
  is searched against the same index. At most 3 searches. Temperature 0, JSON output.
- **Signal:** searches per question. Damage conditions keep the questions, so each question is
  compared with itself on the clean index. The topic shift changes which question is asked at
  each position, so its row compares the mean per position.
- A first, stricter prompt hit the ceiling (every clean question used all 3 searches). The
  committed prompt (`v2`) counts the documents as good enough if one of them addresses the question.

## Findings

Clean: 1.45 searches per question, 75% answered by the first search. A clean question's search
count correlates −0.45 with its first-search nDCG@10, so the agent's dissatisfaction tracks
retrieval quality.

| Condition | nDCG@10 change | Searches vs clean, 95% CI | Questions with more / fewer searches |
|---|---|---|---|
| F1 bge-small, 50% | −0.073 | +0.13 [+0.07, +0.19] | 10% / 2% |
| F1 all-MiniLM, 50% | −0.036 | +0.06 [0.00, +0.12] | 7% / 3% |
| F2 distractors, 90% | −0.015 | +0.02 [−0.02, +0.06] | 4% / 2% |
| Full swap to bge-small (harmless) | +0.053 | −0.10 [−0.18, −0.02] | 6% / 11% |
| Topic shift, 90% (harmless) | 0 by construction | +0.02 [−0.11, +0.14] | n/a: 279 of 323 positions change question |

- **It tracks quality in both directions.** The agent searches more on F1 and less after the swap
  to bge-small, which improves retrieval. Unlike the drift detectors, it doesn't alarm on a
  helpful model upgrade.
- **No alarm on the topic shift.** The shifted questions use about as many searches as the clean
  set. The LLM judge does alarm on topic shift (#74); the agent doesn't read these questions as
  harder.
- **The effect is small.** Damage that costs 0.07 nDCG@10 adds 0.13 searches per question, and
  only 1 question in 10 changes at all. F2 doesn't show.
- **Cost.** Here the decision to search again is an extra model call, about 1 s per question. In
  an agentic RAG system that call already happens, so the count would be free.

**Verdict:** the idea works in principle and behaves correctly on both controls, but at this effect
size it can't compete with the free score detectors (`qpp_max` reaches AUROC 0.89 on F1 in under a
millisecond).

## Notes

- 3 to 9 questions per condition got no usable answer after a retry and are left out.
- This is a rerun from the committed script. The first run (posted on #35 on 11-13) gave +0.11 on
  F1 bge-small, +0.06 on F1 all-MiniLM, +0.01 on F2, −0.13 on the swap and +0.003 on the topic
  shift. Every one of those lies inside this run's interval. The local model isn't bit-for-bit
  repeatable across runs under different machine load, so expect differences of a few hundredths.
- One damage draw and one dataset, so the intervals cover question-to-question variation only.
