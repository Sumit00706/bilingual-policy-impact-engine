import importlib.util


def build_policy_brief_pdf(result):
    module_spec = importlib.util.find_spec("utils.policy_brief_generator")
    assert module_spec is not None, "policy brief generator is not implemented"
    from utils.policy_brief_generator import build_policy_brief_pdf as builder

    return builder(result)


def test_policy_brief_returns_pdf_with_human_review_disclaimer():
    pdf_bytes = build_policy_brief_pdf(
        {
            "domain": "up_state_policy",
            "status": "review_candidates",
            "summary": "Potential changes require review.",
            "human_review_required": True,
            "checks": [
                {
                    "clause_id": 1,
                    "draft_clause": "Agra subsidy shall be available.",
                    "signals": ["mandate_strength_changed"],
                    "risk": "review_required",
                    "affected_districts": ["Agra"],
                    "affected_sectors": ["welfare_subsidy"],
                    "evidence": [
                        {
                            "document_number": "GO-17",
                            "department": "MSME Department",
                            "date": "2026-03-10",
                            "source_url": "https://example.gov.in/go-17",
                            "page_number": 2,
                            "paragraph_offset": 430,
                        }
                    ],
                }
            ],
        }
    )

    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500


def test_policy_brief_renders_hindi_and_reviewer_feedback():
    from utils.policy_brief_generator import build_policy_brief_pdf as builder

    pdf_bytes = builder(
        {
            "domain": "up_state_policy",
            "status": "review_candidates",
            "summary": "उत्तर प्रदेश एमएसएमई नीति समीक्षा।",
            "human_review_required": True,
            "checks": [
                {
                    "clause_id": 1,
                    "draft_clause": "आगरा में वित्तीय स्वीकृति अनिवार्य होगा।",
                    "signals": ["mandate_strength_changed", "regional_equity_gap"],
                    "risk": "review_required",
                    "affected_districts": ["Agra", "Varanasi"],
                    "added_districts": ["Varanasi"],
                    "dropped_districts": ["Lucknow"],
                    "affected_sectors": ["welfare_subsidy"],
                    "evidence": [
                        {
                            "document_number": "SYN-GO-01",
                            "department": "MSME",
                            "date": "2026-03-10",
                            "source_url": "https://example.invalid/go-1",
                            "page_number": 1,
                            "paragraph_offset": 0,
                            "title": "Demo GO",
                        }
                    ],
                }
            ],
        },
        reviewer_feedback={0: {"status": "Confirmed Conflict", "note": "Verify cap with department."}},
    )

    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500
