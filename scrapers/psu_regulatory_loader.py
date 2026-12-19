"""Loader for public central power and energy regulatory PDFs."""

from scrapers.policy_pdf_loader import PolicyPdfLoader


class PSURegulatoryLoader(PolicyPdfLoader):
    def __init__(self):
        super().__init__(
            source_name="PSU-REGULATORY",
            allowed_hosts={
                "cea.nic.in",
                "www.cea.nic.in",
                "cercind.gov.in",
                "www.cercind.gov.in",
                "powermin.gov.in",
                "www.powermin.gov.in",
                "mnre.gov.in",
                "www.mnre.gov.in",
            },
            profile_id="psu_regulatory",
            default_language="en",
        )
