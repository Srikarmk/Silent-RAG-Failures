"""Summarize the #35 pilot: searches per question under each condition, against clean.

From the repository root, after agent_pilot.py has run every condition:
    python experiments/agentic_pilot/summarize.py

The damage conditions keep the questions, so each question is compared with itself on the clean
index (paired, 95% bootstrap CI over questions). The topic shift changes which question sits at
each position, and its cache is keyed by question, so its row maps every position back to its
question's search count and compares the mean per position instead. Questions with no usable
answer after a retry (searches = -1) are left out. Writes summary.txt next to the database.
"""

from __future__ import annotations

import dataclasses
import sqlite3

import numpy as np
import pandas as pd
import yaml
from agent_pilot import CONDITIONS, MODEL, OUT, PROMPT_VERSION, ROOT

from silent_rag import data
from silent_rag import run as runner

TOPIC_SHIFT = "H_topic_shift_0.9"
BOOT = 10_000


def bootstrap_ci(x: np.ndarray, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (BOOT, len(x)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def topic_shift_keys() -> tuple[list[str], list[str]]:
    """The cache key of the question at each position, on clean and on topic-shifted traffic."""
    cfg = yaml.safe_load((ROOT / "configs" / "dev.yaml").read_text())
    runner.load_plugins()
    ds = data.load("nfcorpus")
    retriever = runner.default_retriever(cfg)
    clean = retriever.embed_corpus(ds)
    name, sev, params = CONDITIONS[TOPIC_SHIFT]
    inj = runner.INJECTORS[name](**params)
    inj.query_pool = list(clean.query_ids)
    inj.attach(retriever, clean)
    state = inj.apply(clean, sev, seed=runner.injector_seed(0, 0))
    if state.query_embeddings is None:
        state = dataclasses.replace(state, query_embeddings=retriever.embed_queries(state.query_texts))
    def keys(s):
        return [f"{q}|{t}" for q, t in zip(s.query_ids, s.query_texts)]

    return keys(clean), keys(state)


def main() -> None:
    db = sqlite3.connect(OUT / "agent_pilot.sqlite")
    runs = pd.read_sql("SELECT cond, qid, searches, first_ndcg, seconds FROM runs WHERE model = ? AND version = ?",
                       db, params=(MODEL, PROMPT_VERSION))
    failed = runs[runs.searches < 0].groupby("cond").size()
    runs = runs[runs.searches > 0]
    clean = runs[runs.cond == "clean"].set_index("qid")
    lines = [f"model {MODEL}, prompt {PROMPT_VERSION}, at most 3 searches, top 5 documents",
             (f"clean: {len(clean)} questions, {clean.searches.mean():.2f} searches per question, "
              f"{(clean.searches == 1).mean():.0%} answered by the first search, "
              f"median {clean.seconds.median():.1f} s per question"),
             (f"correlation of a clean question's searches with its first-search nDCG@10: "
              f"{clean.searches.corr(clean.first_ndcg):.2f}"), ""]
    rows = []
    for cond in CONDITIONS:
        if cond == "clean" or cond not in set(runs.cond):
            continue
        g = runs[runs.cond == cond].set_index("qid")
        if cond == TOPIC_SHIFT:
            clean_keys, keys = topic_shift_keys()
            shifted = np.array([g.searches.get(k, np.nan) for k in keys], dtype=float)
            shifted = shifted[~np.isnan(shifted)]
            base = clean.searches.to_numpy(dtype=float)
            diff = shifted.mean() - base.mean()
            rng = np.random.default_rng(0)
            boot = [rng.choice(shifted, len(shifted)).mean() - rng.choice(base, len(base)).mean() for _ in range(BOOT)]
            lo, hi = np.quantile(boot, [0.025, 0.975])
            moved = sum(a != b for a, b in zip(clean_keys, keys))
            rows.append({"condition": cond, "questions": len(shifted), "nDCG@10 change": "0 by construction",
                         "searches vs clean": f"{diff:+.3f} [{lo:+.2f}, {hi:+.2f}]",
                         "more / fewer": f"n/a ({moved} of {len(keys)} positions changed question)"})
            continue
        both = g.join(clean, rsuffix="_clean", how="inner")
        d = (both.searches - both.searches_clean).to_numpy(dtype=float)
        lo, hi = bootstrap_ci(d)
        rows.append({"condition": cond, "questions": len(both),
                     "nDCG@10 change": f"{(both.first_ndcg - both.first_ndcg_clean).mean():+.3f}",
                     "searches vs clean": f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]",
                     "more / fewer": f"{(d > 0).mean():.0%} / {(d < 0).mean():.0%}"})
    table = pd.DataFrame(rows).to_string(index=False)
    lines += [table, "", "no usable answer after a retry: " + ", ".join(f"{c} {n}" for c, n in failed.items())]
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
