import pandas as pd
import pytest

from utils import country_config


def get_domain_profile(profile_id=None):
    resolver = getattr(country_config, "get_domain_profile", None)
    assert callable(resolver), "domain profile resolver is not implemented"
    if profile_id is None:
        return resolver()
    return resolver(profile_id)


def test_domain_profiles_default_to_existing_diplomacy_mode():
    profile = get_domain_profile()

    assert profile["id"] == "diplomacy"
    assert profile["status"] == "active"


def test_domain_profiles_expose_future_modes_without_claiming_they_are_ready():
    up_go = get_domain_profile("up_state_policy")
    psu_energy = get_domain_profile("psu_regulatory")

    assert up_go["status"] == "planned"
    assert "hi" in up_go["languages"]
    assert psu_energy["status"] == "planned"


def test_unknown_domain_profile_fails_with_supported_ids():
    with pytest.raises(ValueError, match="diplomacy.*up_state_policy.*psu_regulatory"):
        get_domain_profile("unknown")


def test_domain_profile_results_are_safe_to_modify():
    first_read = get_domain_profile()
    first_read["name"] = "Changed by caller"

    assert get_domain_profile()["name"] != "Changed by caller"


def test_issue_tagger_keeps_diplomacy_as_the_compatible_default():
    from utils.issue_tagging import add_issue_tags

    documents = pd.DataFrame({"cleaned": ["Trade and investment cooperation expanded."]})
    tagged = add_issue_tags(documents)

    assert tagged.loc[0, "issue_tags"] == ["economy"]


def test_domain_config_preserves_bilateral_pairs_and_adds_policy_profiles():
    from utils.domain_config import DOMAIN_PROFILES

    diplomacy = DOMAIN_PROFILES["diplomacy"]
    assert ("india", "japan") in diplomacy["country_pairs"]
    assert ("india", "france") in diplomacy["country_pairs"]
    assert "up_state_policy" in DOMAIN_PROFILES
    assert "psu_regulatory" in DOMAIN_PROFILES


def test_up_state_profile_covers_all_districts_and_noida_alias():
    from utils.domain_config import get_domain_profile

    profile = get_domain_profile("up_state_policy")

    assert len(profile["districts"]) == 75
    assert profile["district_aliases"]["noida"] == "Gautam Buddha Nagar"
    assert "Agra" in profile["districts"]
    assert "Lucknow" in profile["districts"]


def test_issue_tagger_uses_up_policy_categories_and_districts():
    from utils.issue_tagging import add_issue_tags

    documents = pd.DataFrame(
        {
            "cleaned": [
                "Agra beneficiaries receive subsidy after compliance inspection."
            ]
        }
    )
    tagged = add_issue_tags(documents, profile_id="up_state_policy")

    assert "welfare_subsidy" in tagged.loc[0, "issue_tags"]
    assert "regulatory_compliance" in tagged.loc[0, "issue_tags"]
    assert tagged.loc[0, "districts_mentioned"] == ["Agra"]


def test_issue_tagger_uses_psu_regulatory_categories():
    from utils.issue_tagging import add_issue_tags

    documents = pd.DataFrame(
        {"cleaned": ["CERC approved tariff for transmission infrastructure."]}
    )
    tagged = add_issue_tags(documents, profile_id="psu_regulatory")

    assert "capex_infrastructure" in tagged.loc[0, "issue_tags"]
    assert "tariff_environment_compliance" in tagged.loc[0, "issue_tags"]
