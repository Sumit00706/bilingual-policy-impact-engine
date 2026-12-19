"""data.gov.in (OGD India) structured ingestion client.

Revived from ``archive/legacy_scrapers/data_gov_in_ingestion.py`` to enrich
Uttar Pradesh State Governance & district-level economic/MSME datasets.

Never hardcodes or logs API keys. Put your key in a local ``.env`` file
(already gitignored):
    DATA_GOV_IN_API_KEY=your_key_here

Usage:
    .venv\\Scripts\\python.exe scrapers/data_gov_in_ingestion.py \\
        --resource-id <ogd-resource-id> \\
        --tag up_districts \\
        --max-records 1000
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

OGD_OUTPUT_DIR = PROJECT_ROOT / "data" / "policy_corpora" / "ogd"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OGDQuery:
    resource_id: str
    format: str = "json"
    limit: int = 100
    max_records: int = 5000
    offset: int = 0
    extra_params: Tuple[Tuple[str, str], ...] = ()


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _require_key() -> str:
    key = os.getenv("DATA_GOV_IN_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "DATA_GOV_IN_API_KEY is not set. Add it to your local .env file "
            "(DATA_GOV_IN_API_KEY=...) before running OGD ingestion."
        )
    return key


def fetch_ogd_records(query: OGDQuery, timeout_s: int = 30, retries: int = 2) -> Dict:
    """Fetch paginated JSON records from api.data.gov.in up to max_records."""
    api_key = _require_key()
    resource_id = str(query.resource_id).strip()
    if not resource_id:
        raise ValueError("resource_id is required")

    base_url = f"https://api.data.gov.in/resource/{resource_id}"
    collected = []
    total = None
    limit = max(1, int(query.limit))
    offset = max(0, int(query.offset))
    max_records = max(1, int(query.max_records))
    extra = list(query.extra_params or ())
    max_attempts = max(1, int(retries) + 1)

    while True:
        params: Dict[str, object] = {
            "api-key": api_key,
            "format": query.format,
            "limit": limit,
            "offset": offset,
        }
        for k, v in extra:
            if k and v is not None:
                params[str(k)] = str(v)

        resp = None
        last_err = ""
        for attempt in range(1, max_attempts + 1):
            try:
                resp = requests.get(base_url, params=params, timeout=timeout_s)
                if resp.status_code in {502, 503, 504}:
                    last_err = f"HTTP {resp.status_code} from api.data.gov.in"
                    if attempt < max_attempts:
                        time.sleep(attempt * 2)
                        continue
                    raise RuntimeError(
                        f"api.data.gov.in is currently unavailable ({last_err}). Try again later or download the CSV manually."
                    )
                break
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                last_err = type(exc).__name__
                if attempt < max_attempts:
                    time.sleep(attempt * 2)
                    continue
                raise RuntimeError(
                    f"api.data.gov.in timed out or refused connection after {max_attempts} attempt(s) ({last_err}). "
                    "The upstream portal may be down — try again later or place a downloaded CSV in data/policy_corpora/ogd/."
                ) from None

        if resp is None or resp.status_code != 200:
            code = resp.status_code if resp is not None else "no response"
            raise RuntimeError(f"data.gov.in request failed: HTTP {code}")

        payload = resp.json()
        records = payload.get("records") or payload.get("data") or []
        if not isinstance(records, list):
            raise RuntimeError("Unexpected API response shape: records is not a list")

        if total is None:
            try:
                total = int(
                    payload.get("total", payload.get("total_records", payload.get("count", 0))) or 0
                )
            except Exception:
                total = None

        collected.extend(records)
        if len(collected) >= max_records:
            collected = collected[:max_records]
            break

        if len(records) < limit:
            break

        offset += limit

    return {
        "resource_id": resource_id,
        "base_url": base_url,
        "rows": int(len(collected)),
        "reported_total": total,
        "records": collected,
    }


def write_ogd_outputs(result: Dict, tag: str = "ogd", output_dir: Path | None = None) -> Dict:
    """Persist fetched OGD records CSV + provenance report JSON (without API keys)."""
    target_dir = output_dir or OGD_OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = _utc_stamp()
    out_csv = target_dir / f"data_gov_in_{tag}_{stamp}.csv"
    out_report = target_dir / f"data_gov_in_{tag}_{stamp}.json"

    df = pd.DataFrame(result.get("records") or [])
    df.to_csv(out_csv, index=False, encoding="utf-8")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "resource_id": result.get("resource_id"),
        "base_url": result.get("base_url"),
        "rows": int(result.get("rows", 0)),
        "reported_total": result.get("reported_total"),
        "outputs": {
            "records_csv": str(out_csv.relative_to(PROJECT_ROOT)) if out_csv.is_relative_to(PROJECT_ROOT) else str(out_csv),
            "report_json": str(out_report.relative_to(PROJECT_ROOT)) if out_report.is_relative_to(PROJECT_ROOT) else str(out_report),
        },
    }
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def fetch_and_write(
    query: OGDQuery,
    tag: str = "ogd",
    output_dir: Path | None = None,
    timeout_s: int = 30,
    retries: int = 2,
) -> Dict:
    result = fetch_ogd_records(query, timeout_s=timeout_s, retries=retries)
    return write_ogd_outputs(result, tag=tag, output_dir=output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch a dataset from OGD India (data.gov.in).")
    parser.add_argument("--resource-id", required=True, help="OGD India API resource UUID.")
    parser.add_argument("--tag", default="up_ogd", help="Output filename tag.")
    parser.add_argument("--limit", type=int, default=100, help="Page size per API call.")
    parser.add_argument("--max-records", type=int, default=1000, help="Maximum rows to fetch.")
    parser.add_argument("--timeout", type=int, default=30, help="Read timeout per request in seconds.")
    parser.add_argument("--retries", type=int, default=2, help="Retries on timeout or 502/503/504.")
    parser.add_argument(
        "--filter",
        action="append",
        default=[],
        help="Optional query filter as key=value (e.g. filters[state_name]=Uttar Pradesh).",
    )
    args = parser.parse_args()

    extra = []
    for raw in args.filter:
        if "=" in raw:
            k, v = raw.split("=", 1)
            extra.append((k.strip(), v.strip()))

    try:
        report = fetch_and_write(
            OGDQuery(
                resource_id=args.resource_id,
                limit=args.limit,
                max_records=args.max_records,
                extra_params=tuple(extra),
            ),
            tag=args.tag,
            timeout_s=args.timeout,
            retries=args.retries,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
