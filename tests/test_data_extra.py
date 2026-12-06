"""Loader rules for the extra held-out sets: probe holdout and ArguAna's self-documents."""

import pytest

from silent_rag import data
from silent_rag import run as runner


def fake_tables(n_queries=10, self_docs=()):
    corpus = [{"_id": f"d{i}", "title": "", "text": f"doc {i}"} for i in range(20)]
    corpus += [{"_id": q, "title": "", "text": "a query as a doc"} for q in self_docs]
    queries = [{"_id": f"q{i}", "text": f"query {i}"} for i in range(n_queries)]
    qrels = [{"query-id": f"q{i}", "corpus-id": f"d{i}", "score": 1} for i in range(n_queries)]
    return lambda src, split: (corpus, queries, qrels)


@pytest.fixture
def toy_source(monkeypatch):
    def install(**src):
        monkeypatch.setitem(data.SOURCES, "toy", {"repo": "x", "revision": "y", "qrels": "z", "qrels_revision": "w", **src})
    return install


def test_probe_holdout_splits_test_queries_into_disjoint_probe_and_scored_sets(monkeypatch, toy_source):
    toy_source(probe_holdout=3)
    monkeypatch.setattr(data, "_beir_tables", fake_tables())
    test, probes = data.load("toy"), data.load("toy", split="train")
    assert len(probes.queries) == 3 and len(test.queries) == 7
    assert not set(test.queries) & set(probes.queries)
    assert set(test.queries) | set(probes.queries) == {f"q{i}" for i in range(10)}
    assert data.load("toy", split="train").queries == probes.queries  # fixed, not random per call
    with pytest.raises(ValueError, match="only test qrels"):
        data.load("toy", split="dev")


def test_drop_query_docs_removes_documents_that_are_queries(monkeypatch, toy_source):
    toy_source(drop_query_docs=True)
    monkeypatch.setattr(data, "_beir_tables", fake_tables(self_docs=("q1", "q2")))
    ds = data.load("toy")
    assert "q1" not in ds.corpus and "q2" not in ds.corpus and len(ds.corpus) == 20


def test_drop_query_docs_refuses_to_drop_a_relevant_document(monkeypatch, toy_source):
    toy_source(drop_query_docs=True)
    tables = fake_tables(self_docs=("q1",))
    corpus, queries, qrels = tables(None, None)
    qrels = qrels + [{"query-id": "q0", "corpus-id": "q1", "score": 1}]
    monkeypatch.setattr(data, "_beir_tables", lambda src, split: (corpus, queries, qrels))
    with pytest.raises(ValueError, match="relevant to a query"):
        data.load("toy")


def test_extra_sets_are_held_out_and_pinned():
    extra = {"scidocs", "arguana", "cqadupstack_android", "cqadupstack_programmers"}
    assert extra <= runner.HELD_OUT
    with pytest.raises(SystemExit, match="held out"):
        runner.check_datasets(["SciDocs"], final=False)
    for name in extra:
        src = data.SOURCES[name]
        assert len(src["revision"]) == 40 and len(src["qrels_revision"]) == 40
        assert src["probe_holdout"] >= 100  # the canary draws n=100
