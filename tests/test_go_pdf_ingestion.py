from importlib import import_module, util
from io import BytesIO

from reportlab.pdfgen import canvas


def _ingestion_module():
    module_spec = util.find_spec("scrapers.go_pdf_ingestion")
    assert module_spec is not None, "GO PDF ingestion module is not implemented"
    return import_module("scrapers.go_pdf_ingestion")


def _pdf_bytes(page_texts):
    output = BytesIO()
    document = canvas.Canvas(output)
    for page_text in page_texts:
        document.drawString(72, 720, page_text)
        document.showPage()
    document.save()
    return output.getvalue()


def test_hindi_quality_gate_accepts_devanagari_text():
    module = _ingestion_module()

    result = module.assess_extracted_text("यह शासनादेश उत्तर प्रदेश सरकार द्वारा जारी किया गया।", "hi")

    assert result["status"] == "ready"
    assert result["reason"] is None


def test_hindi_quality_gate_rejects_garbled_glyph_mapping():
    module = _ingestion_module()

    result = module.assess_extracted_text("यह शासनादेश".encode().decode("latin-1"), "hi")

    assert result["status"] == "needs_ocr"
    assert result["reason"] == "insufficient_devanagari_text"


def test_hindi_quality_gate_rejects_legacy_font_mojibake_with_some_devanagari():
    module = _ingestion_module()

    result = module.assess_extracted_text(
        "यह शासनादेश इलेÈĚािनकली जारी Ǒकया गया है।",
        "hi",
    )

    assert result["status"] == "needs_ocr"
    assert result["reason"] == "suspicious_legacy_font_mapping"


def test_pdf_extraction_preserves_page_anchors():
    module = _ingestion_module()

    result = module.extract_pdf_pages(_pdf_bytes(["Order first page", "Order second page"]), "en")

    assert result["status"] == "ready"
    assert [page["page_number"] for page in result["pages"]] == [1, 2]
    assert "Order first page" in result["pages"][0]["text"]
    assert "Order second page" in result["pages"][1]["text"]


def test_ocr_status_is_explicit_when_provider_is_unavailable(monkeypatch):
    module = _ingestion_module()

    monkeypatch.setattr(module, "_find_ocr_executable", lambda: None)

    status = module.get_ocr_status("hi")

    assert status["available"] is False
    assert status["provider"] == "tesseract"
    assert status["language"] == "hi"


def test_ocr_pdf_pages_returns_anchored_text_from_provider():
    module = _ingestion_module()
    page_images_seen = []

    def provider(page_image, language):
        page_images_seen.append(language)
        return "यह उत्तर प्रदेश शासनादेश है।"

    result = module.ocr_pdf_pages(
        _pdf_bytes(["स्कैनed पृष्ठ"]),
        language="hi",
        provider=provider,
    )

    assert result["status"] == "ready"
    assert page_images_seen == ["hin"]
    assert result["pages"][0]["page_number"] == 1
    assert "शासनादेश" in result["pages"][0]["text"]


def test_ocr_pdf_pages_returns_unavailable_without_fake_text(monkeypatch):
    module = _ingestion_module()
    monkeypatch.setattr(module, "_find_ocr_executable", lambda: None)

    result = module.ocr_pdf_pages(_pdf_bytes(["स्कैनed पृष्ठ"]), language="hi")

    assert result["status"] == "needs_ocr"
    assert result["reason"] == "ocr_provider_unavailable"
    assert result["pages"] == []
