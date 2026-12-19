"""Generate printable policy screening briefs with HarfBuzz/PyMuPDF Devanagari shaping."""

from __future__ import annotations

import html
import os
import textwrap
from io import BytesIO
from pathlib import Path
from typing import Any

from utils.ui_labels import format_check_explanation, humanize_label

_FONT_CANDIDATES = (
    ("C:/Windows/Fonts/mangal.ttf", "C:/Windows/Fonts/mangalb.ttf"),
    ("C:/Windows/Fonts/Nirmala.ttf", "C:/Windows/Fonts/NirmalaB.ttf"),
    (
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
    ),
    (
        "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
        "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
    ),
    (
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ),
)


def _find_devanagari_font() -> str | None:
    env_font = os.getenv("POLICY_BRIEF_FONT_PATH", "").strip()
    candidates = ((env_font, env_font),) + _FONT_CANDIDATES if env_font else _FONT_CANDIDATES
    for regular_path, _bold_path in candidates:
        if regular_path and Path(regular_path).is_file():
            return str(Path(regular_path).resolve())
    return None


def _render_html(
    result: dict[str, Any],
    reviewer_feedback: dict[int, dict[str, str]] | None = None,
    font_filename: str | None = None,
) -> str:
    esc = html.escape
    font_css = ""
    if font_filename:
        font_css = f"""
        @font-face {{
            font-family: 'PolicyDevanagari';
            src: url('{font_filename}');
        }}
        body {{ font-family: 'PolicyDevanagari', sans-serif; }}
        """
    else:
        font_css = "body { font-family: sans-serif; }"

    checks = result.get("checks") or []
    rows_html = []
    if not checks:
        rows_html.append(
            "<p>No review candidates were returned. This does not establish policy compliance.</p>"
        )
    else:
        for idx, check in enumerate(checks):
            shift = check.get("mandate_shift")
            if shift:
                existing_m = (shift.get("existing") or {}).get("term", "")
                draft_m = (shift.get("draft") or {}).get("term", "")
                shift_text = f"{shift.get('direction', '')} ({existing_m} -> {draft_m})"
            else:
                shift_text = "None detected"

            added_d = ", ".join(check.get("added_districts") or [])
            dropped_d = ", ".join(check.get("dropped_districts") or [])
            affected_d = ", ".join(check.get("affected_districts") or []) or "Not identified"
            district_line = affected_d
            if added_d or dropped_d:
                parts = []
                if added_d:
                    parts.append(f"+Added: {added_d}")
                if dropped_d:
                    parts.append(f"-Dropped: {dropped_d}")
                district_line += f" ({'; '.join(parts)})"

            sectors = ", ".join(humanize_label(s) for s in (check.get("affected_sectors") or [])) or "Not identified"
            signals = ", ".join(humanize_label(s) for s in (check.get("signals") or [])) or "Review Required"
            existing_quote = str(check.get("existing_quote") or "")
            why_flagged = str(check.get("why_flagged") or format_check_explanation(check))

            evidence_blocks = []
            primary_title = ""
            primary_page = None
            for ev in check.get("evidence") or []:
                ev_title = str(ev.get("title") or ev.get("document_number") or "Policy Document").strip()
                ev_page = ev.get("page_number")
                ev_dept = str(ev.get("department") or "").strip()
                if not primary_title:
                    primary_title = ev_title
                    primary_page = ev_page
                cite_parts = [ev_title]
                if ev_page not in (None, ""):
                    cite_parts.append(f"Page {ev_page}")
                clean_cite = ", ".join(cite_parts)
                if ev_dept:
                    clean_cite += f" ({ev_dept})"
                evidence_blocks.append(
                    f"<div><b>Citation:</b> {esc(clean_cite)}<br/>"
                    f"<b>Source:</b> {esc(str(ev.get('source_url', '')))}</div>"
                )

            feedback = (reviewer_feedback or {}).get(idx) or {}
            status = feedback.get("status") or "Pending"
            note = feedback.get("note") or ""
            feedback_html = f"<p><b>Reviewer Decision:</b> {esc(status)}"
            if note:
                feedback_html += f" — {esc(note)}"
            feedback_html += "</p>"

            heading = f"Match {idx + 1} of {len(checks)}"
            if primary_title:
                heading += f" &mdash; {esc(primary_title)}"
                if primary_page not in (None, ""):
                    heading += f" (p. {esc(str(primary_page))})"

            rows_html.append(
                f"""
                <div class="card">
                    <h3>{heading}</h3>
                    <p><b>Existing Enacted Rule (Quote):</b> {esc(existing_quote)}</p>
                    <p><b>Draft Clause:</b> {esc(str(check.get('draft_clause', '')))}</p>
                    <p><b>Why Flagged:</b> {esc(why_flagged)}</p>
                    <p><b>Risk Category:</b> {esc(signals)}</p>
                    <p><b>Mandate Shift:</b> {esc(shift_text)}</p>
                    <p><b>Districts:</b> {esc(district_line)}</p>
                    <p><b>Policy Areas:</b> {esc(sectors)}</p>
                    {''.join(evidence_blocks)}
                    {feedback_html}
                </div>
                """
            )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  {font_css}
  body {{ font-size: 9pt; line-height: 1.4; color: #1f2937; }}
  h1 {{ font-size: 14pt; margin: 0 0 6pt 0; }}
  h3 {{ font-size: 10pt; margin: 0 0 4pt 0; color: #111827; }}
  .warn {{ background: #fef3c7; border: 1px solid #d97706; padding: 6pt 8pt; margin: 8pt 0; }}
  .card {{ border: 1px solid #d1d5db; padding: 8pt; margin: 8pt 0; break-inside: avoid; page-break-inside: avoid; }}
  p {{ margin: 2pt 0; }}
</style>
</head>
<body>
  <h1>Policy Impact Screening Brief</h1>
  <p><b>Domain:</b> {esc(humanize_label(str(result.get('domain', 'unknown'))))} &nbsp;|&nbsp; <b>Status:</b> {esc(humanize_label(str(result.get('status', 'unknown'))))}</p>
  <p><b>Summary:</b> {esc(str(result.get('summary', '')))}</p>
  <div class="warn">
    <b>HUMAN REVIEW REQUIRED:</b> This heuristic screen is not legal advice or a compliance decision.
    Retrieval scores are ranking signals, not probabilities or confidence intervals.
  </div>
  {''.join(rows_html)}
</body>
</html>"""


def _build_with_pymupdf(
    result: dict[str, Any],
    reviewer_feedback: dict[int, dict[str, str]] | None = None,
) -> bytes:
    """Render HTML via PyMuPDF Story (HarfBuzz text shaping for Devanagari conjuncts/matras)."""
    import pymupdf

    font_path = _find_devanagari_font()
    archive = None
    font_filename = None
    if font_path:
        font_file = Path(font_path)
        archive = pymupdf.Archive(str(font_file.parent))
        font_filename = font_file.name

    html_content = _render_html(result, reviewer_feedback=reviewer_feedback, font_filename=font_filename)
    story = pymupdf.Story(html=html_content, archive=archive) if archive else pymupdf.Story(html=html_content)

    mediabox = pymupdf.paper_rect("letter")
    where = mediabox + (36, 36, -36, -36)
    output = BytesIO()
    writer = pymupdf.DocumentWriter(output)
    more = 1
    while more:
        device = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()
    writer.close()
    return output.getvalue()


def _build_with_reportlab_fallback(
    result: dict[str, Any],
    reviewer_feedback: dict[int, dict[str, str]] | None = None,
) -> bytes:
    """Fallback ReportLab renderer if PyMuPDF Story rendering is unavailable."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    def _ascii(value: Any) -> str:
        return str(value or "").encode("ascii", errors="replace").decode("ascii")

    output = BytesIO()
    document = canvas.Canvas(output, pagesize=letter)
    _width, height = letter
    left = 48
    y = height - 52
    line_height = 14

    def write_line(value: Any, *, bold: bool = False) -> None:
        nonlocal y
        if y < 54:
            document.showPage()
            y = height - 52
        document.setFont("Helvetica-Bold" if bold else "Helvetica", 9)
        for wrapped in textwrap.wrap(_ascii(value), width=92) or [""]:
            if y < 54:
                document.showPage()
                y = height - 52
            document.drawString(left, y, wrapped)
            y -= line_height

    document.setTitle("Policy Impact Screening Brief")
    write_line("Policy Impact Screening Brief", bold=True)
    write_line(f"Domain: {result.get('domain', 'unknown')} | Status: {result.get('status', 'unknown')}")
    write_line(f"Summary: {result.get('summary', '')}")
    write_line("HUMAN REVIEW REQUIRED: Heuristic screen only; not legal advice.", bold=True)
    write_line("")

    for idx, check in enumerate(result.get("checks") or []):
        write_line(f"Clause {check.get('clause_id', idx + 1)} | Risk: {check.get('risk', 'review_required')}", bold=True)
        write_line(f"Draft: {check.get('draft_clause', '')}")
        write_line(f"Signals: {', '.join(check.get('signals') or [])}")
        feedback = (reviewer_feedback or {}).get(idx) or {}
        if feedback:
            write_line(f"Reviewer Decision: {feedback.get('status', 'Pending')} - {feedback.get('note', '')}")
        write_line("")

    document.save()
    return output.getvalue()


def build_policy_brief_pdf(
    result: dict[str, Any],
    reviewer_feedback: dict[int, dict[str, str]] | None = None,
) -> bytes:
    """Render policy-screening findings with Devanagari shaping and human-review warnings."""
    try:
        return _build_with_pymupdf(result, reviewer_feedback=reviewer_feedback)
    except Exception:
        return _build_with_reportlab_fallback(result, reviewer_feedback=reviewer_feedback)
