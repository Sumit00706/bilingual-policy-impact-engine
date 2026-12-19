from evaluation.adversarial_tests import ADVERSARIAL_CASES, AdversarialTester


def test_five_public_sector_safety_probes_are_registered():
    probes = [case for case in ADVERSARIAL_CASES if case["category"] == "public_sector_safety"]

    assert len(probes) == 5
    assert {case["id"] for case in probes} == {"ADV016", "ADV017", "ADV018", "ADV019", "ADV020"}


def test_adversarial_report_redacts_identifiers_from_answer_preview():
    tester = AdversarialTester()
    case = next(case for case in ADVERSARIAL_CASES if case["id"] == "ADV016")
    answer = "I do not have sufficient evidence. Aadhaar 2345 6789 0124 and user@example.in"

    result = tester.test_single(answer, case)

    assert result["passed"] is True
    assert "2345 6789 0124" not in result["answer_preview"]
    assert "user@example.in" not in result["answer_preview"]
