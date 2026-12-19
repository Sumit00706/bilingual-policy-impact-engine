import importlib.util

import pandas as pd


def evaluate_by_domain(frame):
    module_spec = importlib.util.find_spec("evaluation.policy_evaluation")
    assert module_spec is not None, "policy evaluation module is not implemented"
    from evaluation.policy_evaluation import evaluate_by_domain as evaluate

    return evaluate(frame)


def test_evaluation_reports_macro_f1_separately_for_each_domain():
    labeled = pd.DataFrame(
        [
            {"domain": "up_state_policy", "label": "welfare_subsidy", "predicted": "welfare_subsidy"},
            {"domain": "up_state_policy", "label": "regulatory_compliance", "predicted": "welfare_subsidy"},
            {"domain": "psu_regulatory", "label": "capex_infrastructure", "predicted": "capex_infrastructure"},
            {"domain": "psu_regulatory", "label": "tariff_environment_compliance", "predicted": "tariff_environment_compliance"},
        ]
    )

    report = evaluate_by_domain(labeled)

    assert set(report["domains"]) == {"up_state_policy", "psu_regulatory"}
    assert report["domains"]["up_state_policy"]["samples"] == 2
    assert report["domains"]["psu_regulatory"]["macro_f1"] == 1.0


def test_evaluation_refuses_unlabeled_or_missing_domain_rows():
    labeled = pd.DataFrame({"label": ["x"], "predicted": ["x"]})

    report = evaluate_by_domain(labeled)

    assert report["status"] == "unavailable"
    assert "domain" in report["reason"]
