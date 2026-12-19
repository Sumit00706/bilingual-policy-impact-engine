from rag.citation_layer import CitationLayer


def test_citation_carries_policy_metadata_and_offsets():
    layer = CitationLayer(min_relevance=0.3)
    chunk = {
        "chunk_id": "go-17-p2-c0",
        "text": "The subsidy ceiling is defined in this clause.",
        "vector_score": 0.82,
        "metadata": {
            "doc_title": "UP MSME Order",
            "year": 2026,
            "source": "UP-SHASANADESH",
            "order_number": "GO-17",
            "department": "MSME Department",
            "date": "2026-03-10",
            "page_number": 2,
            "start_char": 430,
        },
    }

    result = layer.validate_and_cite("The ceiling is defined.", "ceiling?", [chunk])

    assert result.human_review_required is False
    citation = result.citations[0]
    assert citation.document_number == "GO-17"
    assert citation.department == "MSME Department"
    assert citation.document_date == "2026-03-10"
    assert citation.page_number == 2
    assert citation.paragraph_offset == 430


def test_low_relevance_returns_explicit_human_review_flag():
    layer = CitationLayer(min_relevance=0.5)
    chunk = {
        "chunk_id": "go-1-p1-c0",
        "text": "Unrelated text.",
        "vector_score": 0.12,
        "metadata": {"doc_title": "GO-1", "source": "UP-SHASANADESH"},
    }

    result = layer.validate_and_cite("No supported answer", "query", [chunk])

    assert result.is_grounded is False
    assert result.human_review_required is True
    assert result.citations == []


def test_rag_query_serializes_policy_citations_and_review_flag():
    from rag.rag_pipeline import RAGPipeline

    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.llm_backend = "none"
    pipeline.hybrid_search = type(
        "Search",
        (),
        {"search": lambda self, **kwargs: [{
            "chunk_id": "go-17-p2-c0",
            "text": "A policy clause.",
            "vector_score": 0.1,
            "metadata": {
                "doc_title": "UP MSME Order",
                "source": "UP-SHASANADESH",
                "order_number": "GO-17",
                "department": "MSME Department",
                "date": "2026-03-10",
                "page_number": 2,
                "start_char": 430,
            },
        }]},
    )()
    pipeline.citation_layer = CitationLayer(min_relevance=0.5)
    pipeline._format_context_only = lambda chunks: "Evidence unavailable."

    result = pipeline.query("policy question")

    assert result["human_review_required"] is True
    assert result["citations"] == []
