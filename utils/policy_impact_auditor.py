"""Heuristic, evidence-linked bilingual policy change screening for human review."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from utils.domain_config import get_domain_profile
from utils.issue_tagging import add_issue_tags
from utils.ui_labels import format_check_explanation

_MODALITY_LEVELS = {
    # English
    "may": 1,
    "can": 1,
    "optional": 1,
    "should": 2,
    "must": 3,
    "shall": 3,
    "required": 3,
    "mandatory": 3,
    "may not": 3,
    "must not": 4,
    "shall not": 4,
    "prohibited": 4,
    # Hindi
    "सकता": 1,
    "सकती": 1,
    "सकते": 1,
    "वैकल्पिक": 1,
    "चाहिए": 2,
    "आवश्यक": 3,
    "अनिवार्य": 3,
    "होगा": 3,
    "होगी": 3,
    "लागू होगा": 3,
    "अनुमन्य नहीं": 4,
    "नहीं होगा": 4,
    "प्रतिबंधित": 4,
    "निषिद्ध": 4,
}
_NUMERIC_PATTERN = re.compile(
    r"(?<!\w)(₹\s*\d+(?:[,.]\d+)*(?:\s*(?:lakh|crore|लाख|करोड़))?|\d+(?:[,.]\d+)*\s*(?:lakh|crore|लाख|करोड़|rupees?|रुपये|%|percent|प्रतिशत|days?|दिन|months?|माह|महीने|years?|वर्ष|साल|mw|kv)?)(?!\w)",
    re.IGNORECASE,
)
_BARE_YEAR_PATTERN = re.compile(r"^(?:19|20)\d{2}$")


_POLICY_TYPO_MAP = {
    "intensives": "incentives",
    "intensive": "incentive",
    "incetive": "incentive",
    "incetives": "incentives",
    "subsdiy": "subsidy",
    "subcidy": "subsidy",
    "exemtion": "exemption",
    "exemptoin": "exemption",
    "eligiblity": "eligibility",
    "commnuity": "community",
}
_POLICY_SYNONYMS = {
    "sc": "scheduled caste",
    "st": "scheduled tribe",
    "obc": "other backward",
}
_GEO_RESTRICTION_PATTERN = re.compile(
    r"\b(?:only in|restricted to|limited to|applicable (?:only )?to|exclud(?:e|es|ing)|except in)\b",
    re.IGNORECASE,
)
_SECTION_NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+){1,}\b\.?")
_LIST_INDEX_PATTERN = re.compile(r"(?:^|[\s;])(\d{1,3})\.(?=\s+[A-Za-z\u0900-\u097f])")
_INSTITUTION_ADDRESS_PATTERN = re.compile(
    r"(?:institute of[^.,\n]{0,80}|secretariat|directorate[^.,\n]{0,60}|corporation|commission|authority|headquarters?|office)\s*,\s*([A-Za-z ]{3,25})",
    re.IGNORECASE,
)
_POLICY_MECHANISM_TERMS = {
    "subsidy", "incentive", "incentives", "grant", "reimbursement", "exemption", "waiver",
    "scheduled", "caste", "tribe", "sc", "st", "obc", "women", "capital", "interest",
    "stamp", "duty", "tariff", "solar", "metering", "emission", "loan", "allowance",
    "अनुदान", "सब्सिडी", "प्रोत्साहन", "छूट", "स्टाम्प", "लाभार्थी",
}


def _normalize_policy_query(text: str) -> str:
    """Fix common policy typos and expand abbreviations for retrieval & matching."""
    raw = str(text or "")
    for typo, fix in _POLICY_TYPO_MAP.items():
        raw = re.sub(rf"\b{re.escape(typo)}\b", fix, raw, flags=re.IGNORECASE)
    expanded = raw
    for abbr, full in _POLICY_SYNONYMS.items():
        if re.search(rf"\b{re.escape(abbr)}\b", raw, flags=re.IGNORECASE) and full not in raw.lower():
            expanded = f"{expanded} ({full})"
    return expanded


def _is_glossary_or_appendix_chunk(text: str) -> bool:
    """Detect numbered abbreviation glossaries or district appendix tables."""
    s = str(text or "")
    low = s.lower()
    if "abbreviations" in low and len(re.findall(r"\b\d{1,2}\.?\s+[A-Z]{2,6}\b", s)) >= 5:
        return True
    abbr_pairs = len(re.findall(r"\b\d{1,2}\.?\s+[A-Z]{2,6}\s+[A-Z][a-z]+", s))
    if abbr_pairs >= 6:
        return True
    return False


def _strip_institutional_district_addresses(text: str, districts: list[str]) -> list[str]:
    """Drop district names that appear solely as an institution/office mailing address."""
    if not districts:
        return []
    addressed = {
        match.group(1).strip().lower()
        for match in _INSTITUTION_ADDRESS_PATTERN.finditer(str(text or ""))
    }
    return [d for d in districts if d.lower() not in addressed]


def _shares_policy_mechanism(existing_excerpt: str, draft_clause: str) -> bool:
    """Ensure numeric comparisons happen only when clauses discuss a shared policy mechanism."""
    ex_tokens = set(re.findall(r"[\w\u0900-\u097f]+", str(existing_excerpt or "").lower()))
    dr_tokens = set(re.findall(r"[\w\u0900-\u097f]+", str(draft_clause or "").lower()))
    ex_mech = ex_tokens & _POLICY_MECHANISM_TERMS
    dr_mech = dr_tokens & _POLICY_MECHANISM_TERMS
    return bool(ex_mech & dr_mech)


def _split_clauses(text: str) -> list[str]:
    clauses = re.split(r"\r?\n+|(?<=[.!?।])\s+", str(text or ""))
    return [clause.strip() for clause in clauses if clause.strip()]


def _modality(text: str) -> dict[str, Any] | None:
    normalized = str(text or "").lower()
    found = []
    for term, level in sorted(_MODALITY_LEVELS.items(), key=lambda item: -len(item[0])):
        pattern = rf"(?<!\w){re.escape(term)}(?!\w)"
        if re.search(pattern, normalized):
            found.append((level, term))
    if not found:
        return None
    level, term = max(found)
    return {"term": term, "level": level}


def _classify_numeric_unit(value: str) -> str:
    low = value.lower()
    if any(tok in low for tok in ("₹", "lakh", "crore", "rupee", "लाख", "करोड़", "रुपये")):
        return "currency"
    if any(tok in low for tok in ("%", "percent", "प्रतिशत")):
        return "percent"
    if any(tok in low for tok in ("day", "month", "year", "दिन", "माह", "महीने", "वर्ष", "साल")):
        return "duration"
    if any(tok in low for tok in ("mw", "kv")):
        return "capacity"
    return "count"


_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_BILINGUAL_UNIT_REPLACEMENTS = (
    ("₹", " rupees "),
    ("करोड़", " crore"),
    ("लाख", " lakh"),
    ("रुपये", " rupees"),
    ("rupee", "rupees"),
    ("प्रतिशत", "%"),
    ("percent", "%"),
    ("दिन", " days"),
    ("महीने", " months"),
    ("माह", " months"),
    ("वर्ष", " years"),
    ("साल", " years"),
)


def _normalize_bilingual_numeric(raw: str) -> str:
    """Canonicalize Devanagari digits and bilingual Hindi/English policy units."""
    val = str(raw or "").translate(_DEVANAGARI_DIGITS).strip().lower().replace(",", "")
    for src, dst in _BILINGUAL_UNIT_REPLACEMENTS:
        val = val.replace(src, dst)
    val = re.sub(r"\s+", " ", val).strip()
    # Normalize singular English units and spacing before '%'
    val = re.sub(r"\b(\d+(?:\.\d+)?)\s*%\b", r"\1%", val)
    val = re.sub(r"\b(\d+(?:\.\d+)?)\s+day$", r"\1 days", val)
    val = re.sub(r"\b(\d+(?:\.\d+)?)\s+month$", r"\1 months", val)
    val = re.sub(r"\b(\d+(?:\.\d+)?)\s+year$", r"\1 years", val)
    val = re.sub(r"\s+%", "%", val)
    # Put currency unit consistently after number (e.g., "rupees 20 lakh" -> "20 lakh")
    if val.startswith("rupees "):
        rest = val[len("rupees "):].strip()
        val = rest if any(tok in rest for tok in ("lakh", "crore")) else f"{rest} rupees"
    val = val.replace("rupeess", "rupees")
    return re.sub(r"\s+", " ", val).strip()


def _numeric_buckets(text: str) -> dict[str, set[str]]:
    cleaned_text = _SECTION_NUMBER_PATTERN.sub(" ", str(text or ""))
    cleaned_text = _LIST_INDEX_PATTERN.sub(" ", cleaned_text)
    buckets: dict[str, set[str]] = {}
    for match in _NUMERIC_PATTERN.finditer(cleaned_text):
        raw = _normalize_bilingual_numeric(match.group(0))
        if _BARE_YEAR_PATTERN.match(raw):
            continue
        unit = _classify_numeric_unit(raw)
        buckets.setdefault(unit, set()).add(raw)
    return buckets


def _compare_numeric_buckets(
    existing_text: str,
    draft_text: str,
) -> dict[str, dict[str, list[str]]]:
    """Compare numeric thresholds by unit category, ignoring order and bare years."""
    existing_buckets = _numeric_buckets(existing_text)
    draft_buckets = _numeric_buckets(draft_text)
    differences: dict[str, dict[str, list[str]]] = {}
    for unit in sorted(set(existing_buckets) & set(draft_buckets)):
        if existing_buckets[unit] != draft_buckets[unit]:
            differences[unit] = {
                "existing": sorted(existing_buckets[unit]),
                "draft": sorted(draft_buckets[unit]),
            }
    return differences


def _numeric_values(text: str) -> list[str]:
    buckets = _numeric_buckets(text)
    return sorted(val for values in buckets.values() for val in values)


def _opposing_directive(existing_text: str, draft_text: str) -> bool:
    opposites = (
        ("shall", "shall not"),
        ("must", "must not"),
        ("eligible", "ineligible"),
        ("permitted", "prohibited"),
        ("allowed", "not allowed"),
        ("अनुमन्य", "प्रतिबंधित"),
        ("अनुमति", "निषिद्ध"),
        ("पात्र", "अपात्र"),
        ("अनिवार्य", "वैकल्पिक"),
        ("स्वीकृत", "अस्वीकृत"),
        ("लागू होगा", "नहीं होगा"),
    )
    existing = str(existing_text or "").lower()
    draft = str(draft_text or "").lower()
    for positive, negative in opposites:
        if (positive in existing and negative in draft) or (negative in existing and positive in draft):
            return True
    return False


def _extract_relevant_excerpt(existing_text: str, draft_text: str, max_chars: int = 320) -> str:
    """Extract the most relevant existing sentence (+1 neighboring sentence) for side-by-side review."""
    sentences = _split_clauses(existing_text)
    if not sentences:
        return str(existing_text or "")[:max_chars].strip()
    if len(sentences) == 1:
        return sentences[0][:max_chars].strip()

    draft_tokens = {tok for tok in re.findall(r"[\w\u0900-\u097f]+", str(draft_text or "").lower()) if len(tok) > 2}
    best_idx = 0
    best_overlap = -1
    for i, sent in enumerate(sentences):
        sent_tokens = set(re.findall(r"[\w\u0900-\u097f]+", sent.lower()))
        overlap = len(draft_tokens & sent_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = i

    start = max(0, best_idx)
    end = min(len(sentences), best_idx + 2)
    excerpt = " ".join(sentences[start:end]).strip()
    if len(excerpt) > max_chars:
        excerpt = excerpt[: max_chars - 1].rstrip() + "…"
    return excerpt


def _metadata_for_evidence(hit: dict[str, Any]) -> dict[str, Any]:
    metadata = hit.get("metadata", {}) or {}
    return {
        "chunk_id": hit.get("chunk_id", ""),
        "title": metadata.get("doc_title", metadata.get("title", "")),
        "document_number": (
            metadata.get("order_number")
            or metadata.get("go_number")
            or metadata.get("circular_number")
            or ""
        ),
        "department": metadata.get("department", ""),
        "date": metadata.get("date", ""),
        "source_url": metadata.get("url", metadata.get("source_url", "")),
        "page_number": metadata.get("page_number"),
        "paragraph_offset": metadata.get("paragraph_offset", metadata.get("start_char")),
        "retrieval_score": hit.get("score", hit.get("vector_score")),
        "text": str(hit.get("text", "")),
    }


def simulate_policy_impact(
    draft_text: str,
    domain_profile: str,
    retriever: Any,
    top_k: int = 5,
) -> dict[str, Any]:
    """Return review candidates; this function never makes legal conclusions."""
    if not isinstance(draft_text, str) or not draft_text.strip():
        raise ValueError("draft_text must be a non-empty string")
    if len(draft_text) > 50_000:
        raise ValueError("draft_text exceeds the 50000 character limit")
    if top_k < 1 or top_k > 10:
        raise ValueError("top_k must be between 1 and 10")

    profile = get_domain_profile(domain_profile)
    if not profile.get("tagging_enabled"):
        raise ValueError(f"Policy tagging is not enabled for {domain_profile!r}")

    clauses = _split_clauses(draft_text)
    normalized_clauses = [_normalize_policy_query(c) for c in clauses]
    clause_tags = add_issue_tags(
        pd.DataFrame({"cleaned": normalized_clauses}),
        profile_id=domain_profile,
    )
    checks = []
    retrieved_count = 0

    for index, clause in enumerate(clauses):
        normalized_clause = normalized_clauses[index]
        hits = retriever.search(query=normalized_clause, n_results=top_k, mode="hybrid") or []
        retrieved_count += len(hits)
        clause_tags_row = clause_tags.iloc[index]
        draft_districts = list(clause_tags_row.get("districts_mentioned", []) or [])
        draft_sectors = list(clause_tags_row.get("issue_tags", []) or [])
        has_geo_restriction = bool(draft_districts) or bool(_GEO_RESTRICTION_PATTERN.search(normalized_clause))
        filtered_hits = [hit for hit in hits if not _is_glossary_or_appendix_chunk(str(hit.get("text", "")))]
        existing_texts = [str(hit.get("text", "")) for hit in filtered_hits]
        existing_tags_df = (
            add_issue_tags(pd.DataFrame({"cleaned": existing_texts}), profile_id=domain_profile)
            if existing_texts
            else pd.DataFrame()
        )

        for hit_idx, hit in enumerate(filtered_hits):
            existing_text = existing_texts[hit_idx]
            existing_row = existing_tags_df.iloc[hit_idx]
            raw_existing_districts = list(existing_row.get("districts_mentioned", []) or [])
            existing_districts = _strip_institutional_district_addresses(existing_text, raw_existing_districts)
            existing_sectors = list(existing_row.get("issue_tags", []) or [])
            existing_quote = _extract_relevant_excerpt(existing_text, normalized_clause)

            signals = []
            numeric_diffs = (
                _compare_numeric_buckets(existing_quote, normalized_clause)
                if _shares_policy_mechanism(existing_quote, normalized_clause)
                else {}
            )
            if numeric_diffs:
                signals.append("numeric_threshold_difference")

            if _opposing_directive(existing_text, normalized_clause):
                signals.append("opposing_directive_candidate")

            existing_modality = _modality(existing_text)
            draft_modality = _modality(normalized_clause)
            mandate_shift = None
            if existing_modality and draft_modality and existing_modality["level"] != draft_modality["level"]:
                direction = "stronger" if draft_modality["level"] > existing_modality["level"] else "weaker"
                mandate_shift = {
                    "direction": direction,
                    "existing": existing_modality,
                    "draft": draft_modality,
                }
                signals.append("mandate_strength_changed")

            added_districts = sorted(set(draft_districts) - set(existing_districts)) if has_geo_restriction else []
            dropped_districts = sorted(set(existing_districts) - set(draft_districts)) if has_geo_restriction else []
            added_sectors = sorted(set(draft_sectors) - set(existing_sectors))
            dropped_sectors = sorted(set(existing_sectors) - set(draft_sectors))
            if has_geo_restriction and (existing_districts or draft_districts) and (added_districts or dropped_districts):
                signals.append("regional_equity_gap")

            if not signals:
                continue

            check_entry = {
                "clause_id": index + 1,
                "draft_clause": clause,
                "normalized_query": normalized_clause if normalized_clause != clause else None,
                "existing_quote": existing_quote,
                "signals": signals,
                "numeric_values": {
                    "existing": _numeric_values(existing_quote),
                    "draft": _numeric_values(normalized_clause),
                    "differences_by_unit": numeric_diffs,
                },
                "mandate_shift": mandate_shift,
                "affected_districts": sorted(set(draft_districts) | set(existing_districts)) if has_geo_restriction else [],
                "existing_districts": existing_districts,
                "draft_districts": draft_districts,
                "added_districts": added_districts,
                "dropped_districts": dropped_districts,
                "affected_sectors": sorted(set(draft_sectors) | set(existing_sectors)),
                "added_sectors": added_sectors,
                "dropped_sectors": dropped_sectors,
                "evidence": [_metadata_for_evidence(hit)],
                "risk": "review_required",
            }
            check_entry["why_flagged"] = format_check_explanation(check_entry)
            checks.append(check_entry)

    if retrieved_count == 0:
        status = "insufficient_context"
        summary = "No reference clauses were retrieved for comparison."
    elif checks:
        status = "review_candidates"
        summary = "Potential changes were identified; a qualified reviewer must assess the source clauses."
    else:
        status = "no_candidates_detected"
        summary = "No candidate differences were detected by the current heuristics; this is not a compliance determination."

    return {
        "domain": profile["id"],
        "status": status,
        "summary": summary,
        "human_review_required": True,
        "checks": checks,
        "retrieved_chunks": retrieved_count,
        "retrieval_top_k": top_k,
        "limitations": [
            "Heuristic screening only; not legal advice or a compliance decision.",
            "A retrieval score is a ranking signal, not a probability or confidence interval.",
            "A lack of detected differences does not establish that the draft is consistent.",
        ],
    }
