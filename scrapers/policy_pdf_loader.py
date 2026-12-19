"""Shared, provenance-preserving loader for public policy PDFs."""

from __future__ import annotations

from collections.abc import Iterable
from hashlib import sha256
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import requests

from preprocessing.pii_redaction import redact_pii_text
from scrapers.go_pdf_ingestion import extract_pdf_pages, get_ocr_status, ocr_pdf_pages
from utils.domain_config import get_domain_profile

MAX_POLICY_PDF_BYTES = 25 * 1024 * 1024
REQUEST_TIMEOUT = (5, 30)


class PolicyPdfLoader:
    """Load PDF pages from an allowlisted HTTPS origin into a stable row schema."""

    def __init__(
        self,
        source_name: str,
        allowed_hosts: Iterable[str],
        profile_id: str,
        default_language: str,
    ):
        self.source_name = source_name
        self.allowed_hosts = {host.lower().strip() for host in allowed_hosts}
        self.profile = get_domain_profile(profile_id)
        self.default_language = default_language

    def _validate_url(self, url: str) -> str:
        parsed = urlparse(str(url or ""))
        host = (parsed.hostname or "").lower().strip()
        if parsed.scheme != "https" or host not in self.allowed_hosts:
            raise ValueError("PDF URL must use an allowlisted HTTPS host")
        return host

    def load_pdf_url(self, url: str, metadata: dict[str, Any]) -> pd.DataFrame:
        self._validate_url(url)
        response = requests.get(url, timeout=REQUEST_TIMEOUT, allow_redirects=True)
        try:
            response.raise_for_status()
            self._validate_url(response.url)
            content_type = response.headers.get("Content-Type", "").lower()
            if "pdf" not in content_type and content_type != "application/octet-stream":
                raise ValueError("Allowlisted URL did not return a PDF content type")
            pdf_bytes = response.content
        finally:
            response.close()

        if len(pdf_bytes) > MAX_POLICY_PDF_BYTES:
            raise ValueError(f"Policy PDF exceeds {MAX_POLICY_PDF_BYTES} byte limit")
        return self.load_pdf_bytes(pdf_bytes, {**metadata, "url": url})

    def load_pdf_bytes(self, pdf_bytes: bytes, metadata: dict[str, Any]) -> pd.DataFrame:
        missing = [field for field in ("title", "date", "url") if not metadata.get(field)]
        if missing:
            raise ValueError(f"Missing required document metadata: {', '.join(missing)}")
        self._validate_url(metadata["url"])

        language = str(metadata.get("language") or self.default_language).lower()
        extraction = extract_pdf_pages(pdf_bytes, language=language)
        extraction_method = "embedded_text"
        if extraction["status"] == "needs_ocr":
            if not get_ocr_status(language)["available"]:
                raise ValueError(
                    "PDF text extraction is unreliable and the requested OCR language is unavailable"
                )
            extraction = ocr_pdf_pages(pdf_bytes, language=language)
            extraction_method = "tesseract_ocr"

        if extraction["status"] != "ready" or not extraction["pages"]:
            raise ValueError(
                f"PDF extraction did not produce validated text: {extraction['reason']}"
            )

        try:
            document_date = pd.to_datetime(metadata["date"], errors="raise")
        except Exception as exc:
            raise ValueError("Document date must be a valid date") from exc

        document_id = str(metadata.get("document_id") or sha256(metadata["url"].encode()).hexdigest()[:20])
        rows = []
        for page in extraction["pages"]:
            content, redaction_counts = redact_pii_text(str(page["text"]).strip())
            if not content:
                continue
            rows.append(
                {
                    "document_id": document_id,
                    "date": document_date,
                    "year": int(document_date.year),
                    "title": str(metadata["title"]).strip(),
                    "location": str(metadata.get("district") or ""),
                    "signatories": str(metadata.get("signatories") or ""),
                    "content": content,
                    "source": self.source_name,
                    "language": language,
                    "url": str(metadata["url"]).strip(),
                    "department": str(metadata.get("department") or ""),
                    "order_number": str(metadata.get("order_number") or ""),
                    "page_number": int(page["page_number"]),
                    "extraction_method": extraction_method,
                    "pii_redaction_count": sum(redaction_counts.values()),
                    "domain_profile": self.profile["id"],
                }
            )
        if not rows:
            raise ValueError("PDF contained no usable non-empty pages")
        return pd.DataFrame(rows)
