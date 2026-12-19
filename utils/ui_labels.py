"""Single display-label registry so backend snake_case keys never leak to UI or PDFs."""

from __future__ import annotations

from typing import Any

DISPLAY_LABELS: dict[str, str] = {
    # Domains
    "diplomacy": "Bilateral Diplomacy",
    "up_state_policy": "Uttar Pradesh State Policy",
    "psu_regulatory": "PSU & Energy Regulation",
    # Screening statuses
    "review_candidates": "Clauses Flagged for Officer Review",
    "no_candidates_detected": "No Candidate Differences Detected",
    "insufficient_context": "Insufficient Context — Human Review Required",
    "review_required": "Review Required",
    # Screening signals
    "numeric_threshold_difference": "Financial / Numeric Cap Conflict",
    "mandate_strength_changed": "Binding Obligation Shift",
    "opposing_directive_candidate": "Opposing Directive Candidate",
    "regional_equity_gap": "District & Regional Coverage Gap",
    # UP State Policy categories
    "welfare_subsidy": "Direct Financial Incentives & Subsidies",
    "regulatory_compliance": "Licensing, Mandates & Compliance Rules",
    "agriculture": "Agriculture, Irrigation & Farmers",
    "urban_development": "Urban Development & Municipal Governance",
    "msme": "MSME & Industrial Promotion",
    "planning": "State & District Planning",
    # PSU / Energy Regulatory categories
    "capex_infrastructure": "Capital Expenditure & Grid Infrastructure",
    "tariff_environment_compliance": "Tariff & Environmental Compliance",
    "power_regulation": "Power Sector Regulation & Governance",
    "renewables": "Renewable Energy (Solar / Wind / Hydrogen)",
    # Misc
    "other": "General / Uncategorized",
}


def humanize_label(key: str) -> str:
    """Return a plain-English label for any known backend key."""
    raw = str(key or "").strip()
    if not raw:
        return "Unspecified"
    if raw in DISPLAY_LABELS:
        return DISPLAY_LABELS[raw]
    lower = raw.lower()
    if lower in DISPLAY_LABELS:
        return DISPLAY_LABELS[lower]
    return raw.replace("_", " ").strip().title()


def format_check_explanation(check: dict[str, Any]) -> str:
    """Build a concise, grounded, plain-English explanation for why a clause was flagged."""
    parts: list[str] = []

    num_info = check.get("numeric_values") or {}
    diffs_by_unit = num_info.get("differences_by_unit") or {}
    if diffs_by_unit:
        unit_notes = []
        for unit, pair in diffs_by_unit.items():
            old_vals = ", ".join(pair.get("existing") or []) or "none"
            new_vals = ", ".join(pair.get("draft") or []) or "none"
            unit_notes.append(f"{unit.title()}: [{old_vals}] → [{new_vals}]")
        parts.append("Numeric change — " + "; ".join(unit_notes))

    shift = check.get("mandate_shift")
    if shift:
        direction = shift.get("direction", "changed")
        old_term = (shift.get("existing") or {}).get("term", "?")
        new_term = (shift.get("draft") or {}).get("term", "?")
        parts.append(f"Obligation {direction}: '{old_term}' → '{new_term}'")

    signals = set(check.get("signals") or [])
    if "opposing_directive_candidate" in signals:
        parts.append("Potential opposing directive detected between existing and draft wording")

    added_d = check.get("added_districts") or []
    dropped_d = check.get("dropped_districts") or []
    if added_d or dropped_d:
        cov = []
        if added_d:
            cov.append("adds " + ", ".join(added_d))
        if dropped_d:
            cov.append("omits " + ", ".join(dropped_d))
        parts.append("Regional coverage " + " and ".join(cov))

    if not parts:
        return "Flagged for officer review based on retrieved rule similarity."
    return " | ".join(parts)
