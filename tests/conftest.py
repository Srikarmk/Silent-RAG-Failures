import pytest

from silent_rag import pipeline


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    """Keep test runs out of the real embedding cache."""
    monkeypatch.setattr(pipeline, "CACHE_DIR", tmp_path / "embeddings")


@pytest.fixture(autouse=True)
def offline_model_check(request, monkeypatch):
    """F1's replacement-model check reads the local Hugging Face cache (check_config, then attach()).
    Tests use fake models, so it's a no-op unless a test is marked real_model_check."""
    if request.node.get_closest_marker("real_model_check"):
        return
    try:
        from silent_rag.inject.f1_partial_upgrade import PartialUpgrade
    except ImportError:  # a plain install (the monitor job) has no bench extra, so no F1 to patch
        return
    monkeypatch.setattr(PartialUpgrade, "model_checker", staticmethod(lambda *args: None))
