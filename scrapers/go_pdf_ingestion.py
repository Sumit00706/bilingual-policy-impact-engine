"""Extract page-anchored text from government-order PDFs with quality checks."""

from __future__ import annotations

import shutil
import unicodedata
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import Any

from pypdf import PdfReader

_HINDI_LANGUAGE_CODES = {"hi", "hin"}
_MIN_HINDI_LETTER_RATIO = 0.05
_LEGACY_FONT_MARKERS = ("È", "Ě", "Ǒ", "ƣ", "Ʈ", "Þ", "Ư")


def assess_extracted_text(text: str, language: str = "en") -> dict[str, Any]:
    """Flag empty text and Hindi extraction with missing Devanagari glyphs."""
    if not isinstance(text, str) or not text.strip():
        return {"status": "empty", "reason": "no_extractable_text"}

    if str(language or "").strip().lower() in _HINDI_LANGUAGE_CODES:
        if any(marker in text for marker in _LEGACY_FONT_MARKERS):
            return {
                "status": "needs_ocr",
                "reason": "suspicious_legacy_font_mapping",
            }
        letters = [character for character in text if character.isalpha()]
        devanagari_letters = [
            character
            for character in letters
            if "DEVANAGARI" in unicodedata.name(character, "")
        ]
        ratio = len(devanagari_letters) / len(letters) if letters else 0.0
        if ratio < _MIN_HINDI_LETTER_RATIO:
            return {
                "status": "needs_ocr",
                "reason": "insufficient_devanagari_text",
            }

    return {"status": "ready", "reason": None}


def extract_pdf_pages(pdf_bytes: bytes, language: str = "en") -> dict[str, Any]:
    """Extract PDF text by page; suppress text when quality checks fail."""
    if not isinstance(pdf_bytes, bytes) or not pdf_bytes:
        raise ValueError("pdf_bytes must contain a non-empty PDF")

    try:
        reader = PdfReader(BytesIO(pdf_bytes))
        extracted_pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:
        raise ValueError("Unable to read government-order PDF") from exc

    assessment = assess_extracted_text("\n".join(extracted_pages), language)
    usable = assessment["status"] == "ready"
    pages = [
        {
            "page_number": page_number,
            "text": text if usable else "",
            "characters_extracted": len(text),
        }
        for page_number, text in enumerate(extracted_pages, start=1)
    ]

    return {
        "status": assessment["status"],
        "reason": assessment["reason"],
        "page_count": len(extracted_pages),
        "pages": pages,
    }


def _find_ocr_executable() -> str | None:
    """Return the Tesseract executable path if installed."""
    discovered = shutil.which("tesseract")
    if discovered:
        return discovered

    candidates = (
        Path("C:/Program Files/Tesseract-OCR/tesseract.exe"),
        Path("C:/Program Files (x86)/Tesseract-OCR/tesseract.exe"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _tessdata_dir() -> Path | None:
    """Prefer sandbox-local language data, then the Tesseract system directory."""
    project_dir = Path(__file__).resolve().parents[1]
    local_dir = project_dir / "models" / "tessdata"
    if local_dir.is_dir():
        return local_dir

    executable = _find_ocr_executable()
    if executable:
        system_dir = Path(executable).resolve().parent / "tessdata"
        if system_dir.is_dir():
            return system_dir
    return None


def _has_language_data(language: str) -> bool:
    tessdata_dir = _tessdata_dir()
    if tessdata_dir is None:
        return False

    public_language = str(language or "en").strip().lower()
    model_code = "hin" if public_language in _HINDI_LANGUAGE_CODES else "eng"
    return (tessdata_dir / f"{model_code}.traineddata").is_file()


def _ocr_language(language: str) -> str:
    code = str(language or "en").strip().lower()
    return "hin" if code in _HINDI_LANGUAGE_CODES else "eng"


def get_ocr_status(language: str = "en") -> dict[str, Any]:
    """Describe OCR availability without starting OCR or fabricating text."""
    executable = _find_ocr_executable()
    try:
        import pytesseract  # noqa: F401
        python_wrapper_available = True
    except ImportError:
        python_wrapper_available = False

    try:
        import pymupdf  # noqa: F401
        pdf_renderer_available = True
    except ImportError:
        pdf_renderer_available = False

    available = bool(
        executable
        and python_wrapper_available
        and pdf_renderer_available
        and _has_language_data(language)
    )
    public_language = str(language or "en").strip().lower()
    return {
        "available": available,
        "provider": "tesseract",
        "language": public_language,
        "executable": executable,
        "python_wrapper_available": python_wrapper_available,
        "pdf_renderer_available": pdf_renderer_available,
    }


def _default_ocr_provider(page_image: Any, language: str) -> str:
    import pytesseract

    executable = _find_ocr_executable()
    if executable:
        pytesseract.pytesseract.tesseract_cmd = executable

    tessdata_dir = _tessdata_dir()
    config = f"--tessdata-dir {tessdata_dir}" if tessdata_dir else ""
    return pytesseract.image_to_string(page_image, lang=language, config=config)


def ocr_pdf_pages(
    pdf_bytes: bytes,
    language: str = "en",
    provider: Callable[[Any, str], str] | None = None,
) -> dict[str, Any]:
    """OCR a PDF page-by-page and rerun the extraction quality gate."""
    if not isinstance(pdf_bytes, bytes) or not pdf_bytes:
        raise ValueError("pdf_bytes must contain a non-empty PDF")

    if provider is None:
        status = get_ocr_status(language)
        if not status["available"]:
            return {
                "status": "needs_ocr",
                "reason": "ocr_provider_unavailable",
                "provider_status": status,
                "page_count": 0,
                "pages": [],
            }
        provider = _default_ocr_provider

    try:
        import pymupdf

        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError("Unable to render government-order PDF for OCR") from exc

    ocr_language = _ocr_language(language)
    pages = []
    ocr_texts = []

    try:
        for page_number, page in enumerate(document, start=1):
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
            from PIL import Image

            page_image = Image.open(BytesIO(pixmap.tobytes("png")))
            text = provider(page_image, ocr_language)
            text = str(text or "")
            ocr_texts.append(text)
            pages.append(
                {
                    "page_number": page_number,
                    "text": "",
                    "characters_extracted": len(text),
                }
            )
    finally:
        document.close()

    assessment = assess_extracted_text("\n".join(ocr_texts), language)
    usable = assessment["status"] == "ready"
    if usable:
        for page, text in zip(pages, ocr_texts):
            page["text"] = text

    return {
        "status": assessment["status"],
        "reason": assessment["reason"],
        "provider_status": get_ocr_status(language) if provider is _default_ocr_provider else {
            "available": True,
            "provider": "injected",
            "language": ocr_language,
        },
        "page_count": len(pages),
        "pages": pages if usable else [],
    }