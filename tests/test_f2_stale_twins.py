import dataclasses

import numpy as np
import pytest

from silent_rag import run as runner
from silent_rag.inject.base import REGISTRY
from silent_rag.inject.f2_stale_twins import StaleTwins, stale_text
from silent_rag.pipeline import Retriever
from silent_rag.run import load_plugins
from silent_rag.types import Dataset
from test_pipeline import HashEncoder


def toy(n=40):
    """Even docs carry a number and a direction word, so they have an outdated twin; odd docs
    have nothing to edit. Each question's relevant document is its own."""
    corpus = {f"d{i}": f"topic{i} word{i} filler" + (f" with {i + 3} cases increased" if i % 2 == 0 else "")
              for i in range(n)}
    queries = {f"q{i}": f"topic{i} word{i}" for i in range(n)}
    qrels = {f"q{i}": {f"d{i}": 1} for i in range(n)}
    return Dataset("nfcorpus", corpus, queries, qrels)


def twins(ds=None):
    ds = ds or toy()
    clean = Retriever("clean/model", encoder=HashEncoder())
    state = clean.embed_corpus(ds)
    inj = StaleTwins()
    inj.qrels = ds.qrels
    inj.attach(clean, state)
    return inj, state


def test_registered_as_a_harmful_failure():
    load_plugins()
    assert REGISTRY["F2_stale_twins"] is StaleTwins and StaleTwins.harmful


@pytest.mark.parametrize("text, stale", [
    ("In 2008, 45% of 1,200 adults (p < 0.05) had increased risk.", "In 2003, 90% of 2,400 adults (p < 0.10) had decreased risk."),
    ("Higher intake, MORE events in 1999-2003; 0 deaths.", "Lower intake, LESS events in 1994-1998; 1 deaths."),
    ("IL-6, COVID-19, CD4 and a 6-month trial", "IL-6, COVID-19, CD4 and a 6-month trial"),  # names and attributes stay
    ("12,345.67 mg and 3.50 g", "24,691.34 mg and 7.00 g"),
    ("Positive results improved outcomes", "Negative results worsened outcomes"),
])
def test_stale_text_changes_facts_not_names(text, stale):
    assert stale_text(text) == stale


def test_stale_text_leaves_text_without_facts_alone():
    assert stale_text("topic3 word3 filler") == "topic3 word3 filler"


def test_only_relevant_documents_the_edits_change_get_a_twin():
    inj, _ = twins()
    assert inj.twinned == sorted(f"d{i}" for i in range(0, 40, 2))
    assert inj.n_relevant == 40
    assert inj.added_ids == [f"stale:{d}" for d in inj.twinned]


def test_a_document_relevant_to_no_question_gets_no_twin():
    ds = toy()
    ds.qrels = {q: docs for q, docs in ds.qrels.items() if q != "q0"}
    inj, _ = twins(ds)
    assert "d0" not in inj.twinned


@pytest.mark.parametrize("severity, count", [(0.1, 2), (0.5, 10), (0.9, 18), (1.0, 20)])
def test_adds_a_severity_share_of_the_twins_and_keeps_every_original_row(severity, count):
    inj, state = twins()
    grown = inj.apply(state, severity, seed=0)
    n = len(state.doc_ids)
    assert len(grown.doc_ids) == len(grown.doc_texts) == len(grown.doc_embeddings) == n + count
    assert grown.doc_ids[:n] == list(state.doc_ids)
    np.testing.assert_array_equal(grown.doc_embeddings[:n], state.doc_embeddings)
    assert all(d.startswith("stale:") for d in grown.doc_ids[n:])
    assert grown.query_embeddings is state.query_embeddings


def test_twins_are_never_relevant():
    inj, state = twins()
    grown = inj.apply(state, 1.0, seed=0)
    relevant = {d for docs in inj.qrels.values() for d in docs}
    assert not set(grown.doc_ids[len(state.doc_ids):]) & relevant


def test_grows_a_superset_with_severity_and_follows_the_seed():
    inj, state = twins()

    def added(severity, seed):
        return set(inj.apply(state, severity, seed).doc_ids[len(state.doc_ids):])

    assert added(0.1, 0) < added(0.5, 0) < added(0.9, 0)
    assert added(0.5, 0) == added(0.5, 0) != added(0.5, 1)


def test_twins_are_embedded_with_the_clean_model_so_rows_match_their_text():
    inj, state = twins()
    grown = inj.apply(state, 0.5, seed=0)
    fresh = Retriever("clean/model", encoder=HashEncoder()).encode(grown.doc_texts)
    np.testing.assert_allclose(grown.doc_embeddings, fresh, atol=1e-6)


def test_twin_text_is_the_stale_edit_of_its_document():
    inj, state = twins()
    grown = inj.apply(state, 1.0, seed=0)
    text_of = dict(zip(state.doc_ids, state.doc_texts))
    for d, t in zip(grown.doc_ids[len(state.doc_ids):], grown.doc_texts[len(state.doc_ids):]):
        original = text_of[d.removeprefix("stale:")]
        assert t == stale_text(original) != original


def test_needs_the_qrels():
    clean = Retriever("clean/model", encoder=HashEncoder())
    state = clean.embed_corpus(toy())
    with pytest.raises(RuntimeError, match="needs the dataset's qrels"):
        StaleTwins().attach(clean, state)


def test_refuses_a_chunked_index():
    ds = toy()
    clean = Retriever("clean/model", encoder=HashEncoder())
    state = clean.embed_corpus(ds)
    inj = StaleTwins()
    inj.qrels = ds.qrels
    with pytest.raises(ValueError, match="chunked index"):
        inj.attach(clean, dataclasses.replace(state, parent_ids=list(state.doc_ids)))


def test_nothing_to_edit_is_an_error():
    ds = toy()
    ds.corpus = {d: f"{d} plain words filler" for d in ds.corpus}
    with pytest.raises(ValueError, match="none of the 40 relevant documents"):
        twins(ds)


def test_runs_through_the_runner_with_its_qrels_and_hurts_retrieval():
    ds = toy()
    cfg = {
        "datasets": ["nfcorpus"], "model": "clean/model", "window_size": 10, "trials": 2,
        "failures": {"stale": {"injector": "F2_stale_twins", "severities": [1.0]}},
        "detectors": ["ks_top1", "re_embed"],
    }
    df = runner.run(cfg, loader=lambda name: ds, make_retriever=lambda: Retriever("clean/model", encoder=HashEncoder()))
    stale = df[df.failure == "stale"]
    assert stale.expected_harmful.all()
    # a twin shares its document's words, so it competes with it in the top k
    assert (stale.ndcg_drop >= 0).all() and (stale.ndcg_drop > 0).any()
    # every added row is what the clean model makes of its text, so re_embed sees nothing
    assert (stale[stale.detector == "re_embed"].score == 0).all()
