from rag import embeddings


def detect_text_languages(texts):
    detector = getattr(embeddings, "detect_text_languages", None)
    assert callable(detector), "multilingual text detector is not implemented"
    return detector(texts)


def select_embedding_backend(languages, configured_backend=None):
    selector = getattr(embeddings, "select_embedding_backend", None)
    assert callable(selector), "multilingual embedding selector is not implemented"
    return selector(languages, configured_backend=configured_backend)


def test_detect_text_languages_identifies_mixed_english_and_hindi():
    languages = detect_text_languages(
        [
            "The department published the policy.",
            "विभाग ने नीति प्रकाशित की।",
        ]
    )

    assert languages == {"en", "hi"}


def test_mixed_english_hindi_selects_multilingual_local_backend():
    backend = select_embedding_backend({"en", "hi"})

    assert backend == "multilingual"


def test_explicit_embedding_backend_overrides_language_inference():
    backend = select_embedding_backend({"en", "hi"}, configured_backend="openai")

    assert backend == "openai"


def test_english_only_keeps_lightweight_local_backend():
    backend = select_embedding_backend({"en"})

    assert backend == "sentence-transformers"


def test_rag_pipeline_switches_to_isolated_multilingual_index(tmp_path, monkeypatch):
    import pandas as pd

    import rag.embeddings as embedding_module
    import rag.hybrid_search as search_module
    import rag.vector_store as store_module
    from rag.rag_pipeline import RAGPipeline

    class FakeEmbeddingManager:
        def __init__(self, backend=None):
            self.backend = backend or "sentence-transformers"
            self.dimension = 384

    class FakeVectorStore:
        def __init__(self, persist_directory, embedding_dimension):
            self.persist_directory = persist_directory
            self.embedding_dimension = embedding_dimension

    class FakeHybridSearch:
        def __init__(self, vector_store, embedding_manager):
            self.vector_store = vector_store
            self.embedding_manager = embedding_manager

    monkeypatch.setattr(embedding_module, "EmbeddingManager", FakeEmbeddingManager)
    monkeypatch.setattr(store_module, "VectorStore", FakeVectorStore)
    monkeypatch.setattr(search_module, "HybridSearchEngine", FakeHybridSearch)

    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline._embedding_backend_configured = None
    pipeline._base_persist_dir = str(tmp_path / "vectors")
    pipeline.embedding_mgr = FakeEmbeddingManager()
    pipeline.vector_store = object()
    pipeline.hybrid_search = object()

    pipeline._configure_embedding_for_dataframe(
        pd.DataFrame(
            {
                "content": ["The policy is published.", "नीति प्रकाशित की गई।"],
                "language": ["en", "hi"],
            }
        ),
        "content",
    )

    assert pipeline.embedding_mgr.backend == "multilingual"
    assert pipeline.vector_store.persist_directory.endswith("vectors_multilingual")
    assert pipeline.hybrid_search.vector_store is pipeline.vector_store


def test_missing_embedding_model_fails_closed_instead_of_returning_random_vectors():
    import pytest

    manager = embeddings.EmbeddingManager.__new__(embeddings.EmbeddingManager)
    manager.backend = "multilingual"
    manager.model = None
    manager.dimension = 384

    with pytest.raises(RuntimeError, match="real embedding model"):
        manager.embed_texts(["policy text"])