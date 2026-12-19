def simulate_policy_impact(*args, **kwargs):
    import importlib.util

    module_spec = importlib.util.find_spec("utils.policy_impact_auditor")
    assert module_spec is not None, "policy impact auditor is not implemented"
    from utils.policy_impact_auditor import simulate_policy_impact as auditor

    return auditor(*args, **kwargs)


class StubRetriever:
    def __init__(self, results):
        self.results = results
        self.queries = []

    def search(self, query, n_results=5, mode="hybrid"):
        self.queries.append((query, n_results, mode))
        return self.results


def test_simulator_flags_numeric_and_mandate_change_with_traceable_evidence():
    retriever = StubRetriever(
        [
            {
                "chunk_id": "go-17-p2-c0",
                "text": "The subsidy may be provided up to 2 lakh.",
                "score": 0.02,
                "metadata": {
                    "doc_title": "UP MSME Order",
                    "source": "UP-SHASANADESH",
                    "order_number": "GO-17",
                    "department": "MSME Department",
                    "date": "2026-03-10",
                    "page_number": 2,
                    "start_char": 430,
                },
            }
        ]
    )

    result = simulate_policy_impact(
        "Agra beneficiaries shall receive subsidy up to 5 lakh.",
        "up_state_policy",
        retriever,
        top_k=3,
    )

    assert retriever.queries
    assert retriever.queries[0][1] == 3
    assert retriever.queries[0][2] == "hybrid"
    assert result["human_review_required"] is True
    assert result["checks"]
    check = result["checks"][0]
    assert "numeric_threshold_difference" in check["signals"]
    assert check["mandate_shift"]["direction"] == "stronger"
    assert check["evidence"][0]["document_number"] == "GO-17"
    assert "Agra" in check["affected_districts"]


def test_simulator_returns_human_review_when_retrieval_is_empty():
    result = simulate_policy_impact(
        "The scheme will be reviewed next year.",
        "up_state_policy",
        StubRetriever([]),
    )

    assert result["status"] == "insufficient_context"
    assert result["human_review_required"] is True
    assert result["checks"] == []


def test_simulator_ignores_bare_years_and_number_order():
    retriever = StubRetriever(
        [
            {
                "chunk_id": "go-18-p1-c0",
                "text": "Agra subsidy capped at 20 lakh for 30 days in 2024.",
                "score": 0.05,
                "metadata": {"doc_title": "UP Order", "order_number": "GO-18"},
            }
        ]
    )

    result = simulate_policy_impact(
        "In 2026, for 30 days Agra subsidy capped at 20 lakh.",
        "up_state_policy",
        retriever,
    )

    assert result["checks"] == []


def test_simulator_flags_hindi_mandate_opposition_and_district_equity_diff():
    retriever = StubRetriever(
        [
            {
                "chunk_id": "go-19-p1-c0",
                "text": "आगरा और लखनऊ में अनुदान अनुमन्य हो सकता है।",
                "score": 0.05,
                "metadata": {"doc_title": "UP Hindi Order", "order_number": "GO-19"},
            }
        ]
    )

    result = simulate_policy_impact(
        "आगरा और वाराणसी में अनुदान प्रतिबंधित और अनिवार्य होगा।",
        "up_state_policy",
        retriever,
    )

    assert len(result["checks"]) == 1
    check = result["checks"][0]
    assert "mandate_strength_changed" in check["signals"]
    assert "opposing_directive_candidate" in check["signals"]
    assert "regional_equity_gap" in check["signals"]
    assert "Lucknow" in check["dropped_districts"]
    assert "Varanasi" in check["added_districts"]


def test_simulator_normalizes_bilingual_hindi_english_numbers():
    retriever = StubRetriever(
        [
            {
                "chunk_id": "go-20-p1-c0",
                "text": "25 प्रतिशत अनुदान, अधिकतम 20 लाख रुपये, 30 दिन में भुगतान।",
                "score": 0.05,
                "metadata": {"doc_title": "UP Bilingual Order", "order_number": "GO-20"},
            }
        ]
    )

    result = simulate_policy_impact(
        "Subsidy of 25% up to 20 lakh paid within 30 days.",
        "up_state_policy",
        retriever,
    )

    assert result["checks"] == []


def test_simulator_skips_glossary_and_prevents_statewide_false_equity_gaps():
    retriever = StubRetriever(
        [
            {
                "chunk_id": "dc-p20-c0",
                "text": (
                    "28. Basti 29. Sant Kabir Nagar 13 Abbreviations 1. CSS Cross Subsidy Surcharge "
                    "2. DC Data Center 3. DG Diesel Generator 4. EC Empowered Committee "
                    "5. EDC Edge Data Center 6. ESMA Essential Services 7. FAR Floor Area Ratio"
                ),
                "score": 0.02,
                "metadata": {"doc_title": "UP Data Center Policy 2026", "page_number": 20},
            },
            {
                "chunk_id": "msme-p10-c1",
                "text": (
                    "5.4.4. Special training programmes for scheduled caste entrepreneurs. "
                    "5.4.5. The Institute of Entrepreneurship Development, Lucknow would act as nodal agency."
                ),
                "score": 0.02,
                "metadata": {"doc_title": "UP MSME Promotion Policy 2022", "page_number": 10},
            },
        ]
    )

    result = simulate_policy_impact(
        "MSME intensives for SC community increment by 15%",
        "up_state_policy",
        retriever,
    )

    assert result["checks"] == []


def test_simulator_ignores_section_numbers_and_unrelated_land_percentages():
    retriever = StubRetriever(
        [
            {
                "chunk_id": "msme-p6-c1",
                "text": (
                    "5.1.6.1. At least 75 percent of the space available for sale is reserved for MSME units. "
                    "5.1.7. Flatted factory complexes would be promoted in the State."
                ),
                "score": 0.02,
                "metadata": {"doc_title": "UP MSME Promotion Policy 2022", "page_number": 6},
            }
        ]
    )

    result = simulate_policy_impact(
        "MSME intensives for SC community increment by 15%",
        "up_state_policy",
        retriever,
    )

    assert result["checks"] == []
