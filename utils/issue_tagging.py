from __future__ import annotations

import re
from typing import Dict, List, Tuple

import pandas as pd

from utils.domain_config import (
    DIPLOMACY_ISSUE_KEYWORDS as ISSUE_KEYWORDS,
    EQUITY_COMMUNITY_KEYWORDS,
    EQUITY_REGION_KEYWORDS,
    get_domain_profile,
)

EQUITY_REGION_KEYWORDS: Dict[str, List[str]] = EQUITY_REGION_KEYWORDS
EQUITY_COMMUNITY_KEYWORDS: Dict[str, List[str]] = EQUITY_COMMUNITY_KEYWORDS


def _detect_tags(
    text: str,
    keyword_map: Dict[str, List[str]] = ISSUE_KEYWORDS,
) -> Tuple[List[str], Dict[str, int]]:
    t = str(text).lower()
    matched: List[str] = []
    scores: Dict[str, int] = {}

    for tag, kws in keyword_map.items():
        score = sum(t.count(kw) for kw in kws)
        scores[tag] = int(score)
        if score > 0:
            matched.append(tag)

    return matched, scores


def _detect_equity_dimension(text: str, keyword_map: Dict[str, List[str]]) -> Tuple[List[str], Dict[str, int]]:
    t = str(text).lower()
    matched: List[str] = []
    scores: Dict[str, int] = {}
    for key, kws in keyword_map.items():
        score = sum(t.count(kw) for kw in kws)
        scores[key] = int(score)
        if score > 0:
            matched.append(key)
    return matched, scores


def _match_named_entities(text: str, names: List[str], aliases: Dict[str, str]) -> List[str]:
    normalized_text = str(text or "").lower()
    names_by_key = {name.lower(): name for name in names}
    names_by_key.update({alias.lower(): canonical for alias, canonical in aliases.items()})
    found = []
    for match_text, canonical in names_by_key.items():
        pattern = rf"(?<!\w){re.escape(match_text)}(?!\w)"
        if re.search(pattern, normalized_text) and canonical not in found:
            found.append(canonical)
    return found


def add_issue_tags(
    df: pd.DataFrame,
    text_column: str = "cleaned",
    profile_id: str = "diplomacy",
) -> pd.DataFrame:
    profile = get_domain_profile(profile_id)
    if not profile.get("tagging_enabled", False):
        raise ValueError(f"Issue tagging is not enabled for domain profile {profile_id!r}")
    issue_keywords = profile["issue_keywords"]
    region_keywords = profile.get("equity_region_keywords", {})
    community_keywords = profile.get("equity_community_keywords", {})

    if df is None or len(df) == 0:
        return pd.DataFrame()

    out = df.copy()
    # Deduplicate columns in case input dataframe has duplicate column names
    out = out.loc[:, ~out.columns.duplicated()].copy()

    if text_column not in out.columns:
        if "content" in out.columns:
            text_column = "content"
        elif "title" in out.columns:
            text_column = "title"
        else:
            out["issue_tags"] = [[] for _ in range(len(out))]
            out["primary_issue"] = "other"
            return out

    col_data = out[text_column]
    if isinstance(col_data, pd.DataFrame):
        col_data = col_data.iloc[:, 0]

    detected = col_data.fillna("").astype(str).map(lambda text: _detect_tags(text, issue_keywords))
    out["issue_tags"] = detected.map(lambda x: x[0])

    score_maps = detected.map(lambda x: x[1])
    for tag in issue_keywords.keys():
        out[f"issue_{tag}_score"] = score_maps.map(lambda d: int(d.get(tag, 0)))

    def primary_issue(row: pd.Series) -> str:
        best_tag = "other"
        best_score = 0
        for tag in issue_keywords.keys():
            sc = int(row.get(f"issue_{tag}_score", 0))
            if sc > best_score:
                best_score = sc
                best_tag = tag
        return best_tag

    out["primary_issue"] = out.apply(primary_issue, axis=1)

    equity_regions_detected = col_data.fillna("").astype(str).map(
        lambda t: _detect_equity_dimension(t, region_keywords)
    )
    equity_groups_detected = col_data.fillna("").astype(str).map(
        lambda t: _detect_equity_dimension(t, community_keywords)
    )

    out["equity_regions"] = equity_regions_detected.map(lambda x: x[0])
    out["equity_groups"] = equity_groups_detected.map(lambda x: x[0])

    region_scores = equity_regions_detected.map(lambda x: x[1])
    for region in region_keywords.keys():
        out[f"equity_region_{region}_score"] = region_scores.map(lambda d: int(d.get(region, 0)))

    group_scores = equity_groups_detected.map(lambda x: x[1])
    for group in community_keywords.keys():
        out[f"equity_group_{group}_score"] = group_scores.map(lambda d: int(d.get(group, 0)))

    out["districts_mentioned"] = col_data.fillna("").astype(str).map(
        lambda text: _match_named_entities(text, profile.get("districts", []), profile.get("district_aliases", {}))
    )
    out["agencies_mentioned"] = col_data.fillna("").astype(str).map(
        lambda text: _match_named_entities(text, profile.get("agencies", []), {})
    )

    return out


def summarize_issue_counts(
    tagged_df: pd.DataFrame,
    profile_id: str = "diplomacy",
) -> pd.DataFrame:
    if tagged_df is None or len(tagged_df) == 0 or "issue_tags" not in tagged_df.columns:
        return pd.DataFrame(columns=["issue", "documents"])

    profile = get_domain_profile(profile_id)
    counts = {tag: 0 for tag in profile["issue_keywords"].keys()}
    for tags in tagged_df["issue_tags"]:
        if isinstance(tags, list):
            for tag in tags:
                if tag in counts:
                    counts[tag] += 1

    out = pd.DataFrame([
        {"issue": issue, "documents": int(doc_count)}
        for issue, doc_count in counts.items()
    ])
    out = out.sort_values("documents", ascending=False).reset_index(drop=True)
    return out


def summarize_issue_trends(tagged_df: pd.DataFrame) -> pd.DataFrame:
    if tagged_df is None or len(tagged_df) == 0:
        return pd.DataFrame(columns=["year", "issue", "documents"])

    if "year" not in tagged_df.columns:
        if "date" in tagged_df.columns:
            tagged_df = tagged_df.copy()
            tagged_df["date"] = pd.to_datetime(tagged_df["date"], errors="coerce")
            tagged_df["year"] = tagged_df["date"].dt.year
        else:
            return pd.DataFrame(columns=["year", "issue", "documents"])

    rows = []
    for _, row in tagged_df.iterrows():
        year = row.get("year")
        tags = row.get("issue_tags", [])
        if pd.isna(year):
            continue
        if isinstance(tags, list):
            for tag in tags:
                rows.append({"year": int(year), "issue": tag, "documents": 1})

    if not rows:
        return pd.DataFrame(columns=["year", "issue", "documents"])

    out = pd.DataFrame(rows).groupby(["year", "issue"], as_index=False)["documents"].sum()
    out = out.sort_values(["year", "documents"], ascending=[True, False]).reset_index(drop=True)
    return out


def summarize_equity_dimensions(
    tagged_df: pd.DataFrame,
    profile_id: str = "diplomacy",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    region_cols = ["equity_dimension", "documents"]
    group_cols = ["equity_dimension", "documents"]

    if tagged_df is None or len(tagged_df) == 0:
        return pd.DataFrame(columns=region_cols), pd.DataFrame(columns=group_cols)

    profile = get_domain_profile(profile_id)
    region_counts = {k: 0 for k in profile.get("equity_region_keywords", {}).keys()}
    group_counts = {k: 0 for k in profile.get("equity_community_keywords", {}).keys()}

    if "equity_regions" in tagged_df.columns:
        for tags in tagged_df["equity_regions"]:
            if isinstance(tags, list):
                for tag in tags:
                    if tag in region_counts:
                        region_counts[tag] += 1

    if "equity_groups" in tagged_df.columns:
        for tags in tagged_df["equity_groups"]:
            if isinstance(tags, list):
                for tag in tags:
                    if tag in group_counts:
                        group_counts[tag] += 1

    region_df = pd.DataFrame([
        {"equity_dimension": key, "documents": int(value)}
        for key, value in region_counts.items()
    ]).sort_values("documents", ascending=False).reset_index(drop=True)

    group_df = pd.DataFrame([
        {"equity_dimension": key, "documents": int(value)}
        for key, value in group_counts.items()
    ]).sort_values("documents", ascending=False).reset_index(drop=True)

    return region_df, group_df
