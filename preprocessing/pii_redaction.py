"""Deterministic masking for common Indian identifiers and contact details."""

from __future__ import annotations

import re

_PII_PATTERNS = {
    "aadhaar": re.compile(r"(?<!\d)(?:[2-9]\d{3}[ -]?){2}\d{4}(?!\d)"),
    "pan": re.compile(r"(?<![A-Z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Z0-9])", re.IGNORECASE),
    "phone": re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"),
    "email": re.compile(r"(?<![\w.+-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}(?![\w.-])"),
}

_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def is_valid_verhoeff(digits: str) -> bool:
    """Return True if a numeric string satisfies the Verhoeff checksum (used by Aadhaar)."""
    cleaned = re.sub(r"\D", "", str(digits or ""))
    if len(cleaned) != 12 or cleaned[0] in {"0", "1"}:
        return False
    checksum = 0
    for idx, ch in enumerate(reversed(cleaned)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[idx % 8][int(ch)]]
    return checksum == 0


def redact_pii_text(
    text: str,
    *,
    validate_aadhaar_checksum: bool = True,
) -> tuple[str, dict[str, int]]:
    """Mask common identifiers and return per-type match counts.

    Aadhaar candidates are validated against the Verhoeff checksum by default to
    avoid masking 12-digit circular/GO reference numbers.
    """
    redacted = str(text or "")
    counts: dict[str, int] = {}
    for kind, pattern in _PII_PATTERNS.items():
        if kind == "aadhaar" and validate_aadhaar_checksum:
            matched_count = 0

            def _replace_aadhaar(match: re.Match[str]) -> str:
                nonlocal matched_count
                if is_valid_verhoeff(match.group(0)):
                    matched_count += 1
                    return "[REDACTED_AADHAAR]"
                return match.group(0)

            redacted = pattern.sub(_replace_aadhaar, redacted)
            counts[kind] = matched_count
        else:
            redacted, count = pattern.subn(f"[REDACTED_{kind.upper()}]", redacted)
            counts[kind] = count
    return redacted, counts


def summarize_pii_redactions(counts: dict[str, int]) -> list[dict[str, object]]:
    """Return a UI-safe breakdown of masked PII categories (counts only, no raw values)."""
    labels = {
        "aadhaar": "Aadhaar (Verhoeff-validated)",
        "pan": "PAN",
        "phone": "Indian Phone (+91 / 10-digit)",
        "email": "Email Address",
    }
    return [
        {"PII Type": labels.get(kind, kind.upper()), "Count": int(count)}
        for kind, count in counts.items()
        if int(count) > 0
    ]
