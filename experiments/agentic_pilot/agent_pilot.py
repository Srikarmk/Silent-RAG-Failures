"""#35 pilot: does an agent that may search again search more on a damaged index? Dev only, NFCorpus.

For each question: retrieve top 5, ask a local model whether the documents are enough
to answer; if not it writes a new query, searched against the same index. At most
MAX_SEARCHES searches. Per-question search counts are cached in sqlite by
(condition, question, model, prompt version), so conditions can be added later.
Needs Ollama on localhost:11434 with qwen3:30b-a3b. From the repository root:

    python experiments/agentic_pilot/agent_pilot.py <condition> [n_questions]
    python experiments/agentic_pilot/summarize.py
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import yaml

from silent_rag import data
from silent_rag import run as runner
from silent_rag.eval.ground_truth import per_query_ndcg

MODEL = "qwen3:30b-a3b"
PROMPT_VERSION = "v2"
MAX_SEARCHES = 3
DOC_CHARS = 600
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "agentic_pilot"
SYSTEM = (
    "You are the retrieval step of a question-answering assistant over a collection of medical and "
    "nutrition research abstracts. You get a user's question and the documents a search returned. "
    "The documents are good enough if at least one of them directly addresses the question, even if it "
    "doesn't answer it completely. Only if none of them does, write one new search query that is more "
    "likely to find documents that address it. Then leave new_query empty if the documents are good enough."
)
SCHEMA = {"type": "object", "properties": {"enough": {"type": "boolean"}, "new_query": {"type": "string"}},
          "required": ["enough", "new_query"]}

CONDITIONS = {
    "clean": None,
    "F1_bge_0.5": ("F1_partial_upgrade", 0.5, {"alt_model": "BAAI/bge-small-en-v1.5",
                                               "alt_revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"}),
    "F1_minilm_0.5": ("F1_partial_upgrade", 0.5, {"alt_model": "sentence-transformers/all-MiniLM-L6-v2",
                                                  "alt_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"}),
    "F2_0.9": ("F2_distractors", 0.9, {"source": "arguana"}),
    "H_full_swap_bge": ("H_full_swap", 1.0, {"alt_model": "BAAI/bge-small-en-v1.5",
                                             "alt_revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"}),
    "H_topic_shift_0.9": ("H_query_topic_shift", 0.9, {}),
}


def ask(question: str, docs: list[str]) -> dict:
    listing = "\n\n".join(f"<document {i + 1}>\n{d[:DOC_CHARS]}\n</document {i + 1}>" for i, d in enumerate(docs))
    body = {"model": MODEL, "stream": False, "think": False, "options": {"temperature": 0, "num_predict": 200}, "format": SCHEMA,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"<question>\n{question}\n</question>\n\n{listing}"}]}
    req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    # a free-text field can run on; 200 tokens is plenty for a verdict and one query
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(json.loads(r.read())["message"]["content"])
        except (TimeoutError, OSError, ValueError, KeyError):
            if attempt == 1:
                return None


def main() -> None:
    cond = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else None
    cfg = yaml.safe_load((ROOT / "configs" / "dev.yaml").read_text())
    runner.load_plugins()
    ds = data.load("nfcorpus")
    retriever = runner.default_retriever(cfg)
    clean = retriever.embed_corpus(ds)
    state = clean
    if CONDITIONS[cond] is not None:
        name, sev, params = CONDITIONS[cond]
        inj = runner.INJECTORS[name](**params)
        inj.query_pool = list(clean.query_ids)  # ids, as the runner passes them, not positions
        inj.attach(retriever, clean)
        state = inj.apply(clean, sev, seed=runner.injector_seed(0, 0))
        if state.query_embeddings is None:
            state = dataclasses.replace(state, query_embeddings=retriever.embed_queries(state.query_texts))
    text = dict(zip(state.doc_ids, state.doc_texts)) if state.parent_ids is None else None
    OUT.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(OUT / "agent_pilot.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS runs (cond TEXT, qid TEXT, model TEXT, version TEXT, searches INTEGER, "
               "first_ndcg REAL, seconds REAL, trace TEXT, PRIMARY KEY (cond, qid, model, version))")
    order = range(len(state.query_ids)) if n is None else range(min(n, len(state.query_ids)))
    for i in order:
        qid, question = state.query_ids[i], state.query_texts[i]
        if db.execute("SELECT 1 FROM runs WHERE cond=? AND qid=? AND model=? AND version=?",
                      (cond, f"{qid}|{question}", MODEL, PROMPT_VERSION)).fetchone():
            continue
        start = time.perf_counter()
        query, trace, searches = question, [], 0
        q_emb = state.query_embeddings[i:i + 1]
        first_ndcg = None
        while True:
            searches += 1
            ids, _, _ = retriever.search(state, k=5, query_embeddings=q_emb)
            if first_ndcg is None:
                top10, _, _ = retriever.search(state, k=10, query_embeddings=state.query_embeddings[i:i + 1])
                first_ndcg = float(per_query_ndcg(top10, [state.query_ids[i]], ds.qrels, 10)[0])
            verdict = ask(question, [text[d] for d in ids[0]])
            if verdict is None:  # no usable answer twice: record the question as failed, not a search count
                searches = -1
                trace.append({"query": query, "failed": True})
                break
            trace.append({"query": query, "enough": verdict["enough"]})
            if verdict["enough"] or searches >= MAX_SEARCHES:
                break
            query = verdict["new_query"].strip() or question
            q_emb = retriever.embed_queries([query])
        db.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                   (cond, f"{qid}|{question}", MODEL, PROMPT_VERSION, searches, first_ndcg,
                    time.perf_counter() - start, json.dumps(trace)))
        db.commit()
    failed = db.execute("SELECT count(*) FROM runs WHERE cond=? AND model=? AND version=? AND searches < 0",
                        (cond, MODEL, PROMPT_VERSION)).fetchone()[0]
    print(f"{cond}: {failed} questions failed")
    rows = db.execute("SELECT searches, first_ndcg, seconds FROM runs WHERE cond=? AND model=? AND version=? "
                      "AND searches > 0", (cond, MODEL, PROMPT_VERSION)).fetchall()
    s = np.array(rows)
    print(f"{cond}: {len(s)} questions, mean searches {s[:, 0].mean():.2f}, one search {np.mean(s[:, 0] == 1):.0%}, "
          f"mean first-search nDCG@10 {s[:, 1].mean():.3f}, median {np.median(s[:, 2]):.1f} s per question")


if __name__ == "__main__":
    main()
