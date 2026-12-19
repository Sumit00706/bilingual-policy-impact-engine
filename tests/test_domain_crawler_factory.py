from io import BytesIO

import pytest
from reportlab.pdfgen import canvas

from utils import crawler_factory


def get_loader_for_domain(*args, **kwargs):
    factory = getattr(crawler_factory, "get_loader_for_domain", None)
    assert callable(factory), "domain-aware crawler factory is not implemented"
    return factory(*args, **kwargs)


def test_domain_factory_returns_up_loader_for_up_profile():
    loader = get_loader_for_domain("up_state_policy")

    assert loader.__class__.__name__ == "UPPolicyLoader"
    assert loader.source_name == "UP-SHASANADESH"


def test_domain_factory_returns_psu_loader_for_regulatory_profile():
    loader = get_loader_for_domain("psu_regulatory")

    assert loader.__class__.__name__ == "PSURegulatoryLoader"
    assert loader.source_name == "PSU-REGULATORY"


def test_domain_factory_requires_country_pair_for_diplomacy():
    with pytest.raises(ValueError, match="country_pair"):
        get_loader_for_domain("diplomacy")


def test_domain_factory_rejects_unconfigured_pair():
    with pytest.raises(ValueError, match="not configured"):
        get_loader_for_domain("diplomacy", country_pair=("india", "china"))


def _one_page_pdf(text):
    output = BytesIO()
    document = canvas.Canvas(output)
    document.drawString(72, 720, text)
    document.save()
    return output.getvalue()


def test_up_policy_loader_preserves_document_and_page_metadata():
    from scrapers.up_policy_loader import UPPolicyLoader

    loader = UPPolicyLoader()
    result = loader.load_pdf_bytes(
        _one_page_pdf("Government Order English content"),
        {
            "title": "Test order",
            "date": "2026-01-02",
            "url": "https://shasanadesh.up.gov.in/sample.pdf",
            "department": "Urban Development Department",
            "order_number": "GO-123",
            "language": "en",
        },
    )

    assert len(result) == 1
    assert result.loc[0, "order_number"] == "GO-123"
    assert result.loc[0, "department"] == "Urban Development Department"
    assert result.loc[0, "page_number"] == 1
    assert "Government Order" in result.loc[0, "content"]


def test_policy_loader_masks_pii_before_returning_page_text():
    from scrapers.up_policy_loader import UPPolicyLoader

    loader = UPPolicyLoader()
    result = loader.load_pdf_bytes(
        _one_page_pdf("Contact citizen@example.in at 9876543210."),
        {
            "title": "Test order",
            "date": "2026-01-02",
            "url": "https://shasanadesh.up.gov.in/sample.pdf",
            "language": "en",
        },
    )

    assert "citizen@example.in" not in result.loc[0, "content"]
    assert "9876543210" not in result.loc[0, "content"]
    assert result.loc[0, "pii_redaction_count"] == 2


def test_policy_loader_rejects_non_allowlisted_urls():
    from scrapers.up_policy_loader import UPPolicyLoader

    loader = UPPolicyLoader()

    with pytest.raises(ValueError, match="allowlisted HTTPS host"):
        loader.load_pdf_url(
            "http://example.org/order.pdf",
            {"title": "Test", "date": "2026-01-01"},
        )


def test_policy_loader_rejects_redirect_to_non_allowlisted_host(monkeypatch):
    import requests
    from scrapers.up_policy_loader import UPPolicyLoader

    class RedirectResponse:
        status_code = 302
        headers = {"Location": "http://127.0.0.1/private"}
        url = "http://127.0.0.1/private"

        def raise_for_status(self):
            return None

        def close(self):
            pass

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: RedirectResponse())
    loader = UPPolicyLoader()

    with pytest.raises(ValueError, match="allowlisted HTTPS host"):
        loader.load_pdf_url(
            "https://shasanadesh.up.gov.in/start",
            {"title": "Test", "date": "2026-01-01"},
        )
