import pandas as pd

from rag.chunker import DocumentChunker


def test_chunk_dataframe_carries_policy_provenance_metadata():
    frame = pd.DataFrame(
        [
            {
                "title": "UP MSME Order",
                "content": "The subsidy shall be available to eligible enterprises.",
                "date": "2026-03-10",
                "year": 2026,
                "source": "UP-SHASANADESH",
                "url": "https://shasanadesh.up.gov.in/sample.pdf",
                "document_id": "go-17",
                "order_number": "GO-17",
                "department": "MSME Department",
                "language": "en",
                "page_number": 2,
                "domain_profile": "up_state_policy",
            }
        ]
    )

    chunks = DocumentChunker(chunk_size=500).chunk_dataframe(frame)
    metadata = chunks[0].to_dict()

    assert metadata["document_id"] == "go-17"
    assert metadata["order_number"] == "GO-17"
    assert metadata["department"] == "MSME Department"
    assert metadata["date"] == "2026-03-10"
    assert metadata["url"] == "https://shasanadesh.up.gov.in/sample.pdf"
    assert metadata["page_number"] == 2
    assert metadata["domain_profile"] == "up_state_policy"
    assert metadata["start_char"] == 0
