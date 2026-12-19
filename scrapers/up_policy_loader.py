"""Loader for public Uttar Pradesh Government Orders."""

from scrapers.policy_pdf_loader import PolicyPdfLoader


class UPPolicyLoader(PolicyPdfLoader):
    def __init__(self):
        super().__init__(
            source_name="UP-SHASANADESH",
            allowed_hosts={"shasanadesh.up.gov.in"},
            profile_id="up_state_policy",
            default_language="hi",
        )
