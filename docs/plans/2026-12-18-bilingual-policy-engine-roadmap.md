# Bilingual State and Regulatory Policy Engine Implementation Plan

**Goal:** Evolve the English diplomatic-discourse prototype into a transparent, bilingual policy-document analysis portfolio demo, while keeping the current India-Japan/India-France workflow reproducible and unchanged by default.

**Architecture:** Add explicit domain profiles that provide language, source, lexicon, tagging, and evaluation configuration to the existing pipeline. Pilot Hindi-English ingestion and analysis on public Uttar Pradesh Government Orders (GOs); add privacy-aware document handling and a human-reviewed clause-conflict candidate workflow before considering PSU energy regulations. Preserve the existing diplomacy profile as a regression baseline.

**Tech Stack:** Existing Python/pandas/spaCy/NLTK/scikit-learn/SciPy/Streamlit stack; evaluate Hindi tokenization and embedding models against a labeled sample before selecting dependencies. Existing local embedding support in `rag/embeddings.py` is optional and is not, by itself, multilingual preprocessing or validated cross-language matching.

---

## Grounded Starting Point

- `preprocessing/preprocessor.py` loads `en_core_web_sm`, English NLTK stopwords, and has no language parameter.
- `analysis/strategic_shift_enhanced.py` owns fixed economic/security lexicons and directly counts their phrase matches.
- `utils/country_config.py` and `utils/issue_tagging.py` configure countries and keyword tags; they do not yet define selectable product/domain profiles.
- `utils/contradiction_detection.py` heuristically identifies different supportive/cautious keyword stances across sources by year and topic. It does not compare policy clauses or audit a draft GO.
- `dashboard/app.py` already shows the cross-source contradiction scan within the strategic analysis view. A new workflow should be labeled separately and must not imply legal validation.
- `utils/evidence_confidence.py` returns a heuristic quality score from corpus coverage/source/statistical components, not a probability or confidence interval.
- `rag/embeddings.py` supports local Sentence-Transformers and BGE-M3 selection, but may fall back to random vectors when the package/model is unavailable. Any public demo must fail closed rather than use random embeddings for user-visible results.
- Existing tests cover preprocessing, analysis, data loading, pipeline, harvesting, and a binary classifier. Extend those test modules where practical.

## Scope and Non-Goals

**First portfolio release:** Existing diplomacy profile + one UP State Government Order profile, with English/Hindi text ingestion, transparent tags/scores, source-linked evidence, redaction controls, and a human-reviewed possible-conflict report.

**Later extension:** PSU energy/infrastructure regulatory profile, only after representative public documents and a labeled validation set are available.

**Not goals:** Autonomous legal advice, definitive policy-compliance decisions, automated recommendations to government, guaranteed coverage of all Hindi names/PII, a claim that keyword or embedding matches prove semantic equivalence, or a claim that the portfolio guarantees recruitment.

---

## Phase 0: Freeze Baseline and Verify Inputs

**Files:** `tests/`, `data/raw/`, `README.md`, `docs/plans/`

1. Record the current diplomacy behavior, output schema, representative corpora, source URLs, and baseline test results before changing shared code.
2. Inventory available official UP GO source formats (HTML, born-digital PDF, scanned PDF), metadata fields, terms of use, and stable source URLs. Do not assume one source or format is complete.
	- Verified pilot source: the official NIC-hosted Shasanadesh portal exposes direct PDF responses through `frmPDF.aspx?qry=...`; the query token is opaque and must not be treated as a documented metadata API.
	- A public 21-page Hindi GO PDF was extractable through both `pypdf` and PyMuPDF, but native text extraction produced visibly corrupted Devanagari. Tesseract 5.4 and a sandbox-local Hindi `hin.traineddata` model are now provisioned for experiment use. Treat OCR accuracy, document quality, and extraction confidence as measured outputs; a non-empty extraction is not evidence of valid text.
3. Create a small, legally reusable pilot corpus with document IDs, issuing department, date, language, URL, and page/paragraph anchors. Keep private or personal data out of the public demo corpus.
4. Create an annotation guide for document/paragraph labels and possible clause conflicts. Have a second reviewer adjudicate a subset; record disagreements rather than hiding them.
5. Keep hiring/recruitment research separate from code claims. Verify eligibility, deadlines, experience rules, and application links against each current official notification before using them in outreach; the pasted opportunity list is not verified by this engineering plan.

**Exit criteria:** Baseline suite passes; source provenance and reuse rights are recorded; a pilot corpus and annotation protocol are approved; the worktree remains isolated on `experiment/diplomatic-barometer`.

---

## Phase 1: Introduce Domain Profiles Without Breaking Diplomacy

**Files:**
- Modify: `utils/country_config.py`
- Modify: `utils/issue_tagging.py`
- Modify: `analysis/strategic_shift_enhanced.py`
- Modify: `pipeline.py`
- Modify: `dashboard/app.py`
- Test: `tests/test_analysis.py`, `tests/test_pipeline.py`

1. Define a profile contract with stable ID/name, supported languages, source metadata, profile-specific category/issue maps, and evaluation dataset reference.
2. Move the current India-Japan/India-France settings into a `diplomacy` profile without changing the existing default behavior or public output columns.
3. Add a first `up_go` profile with explicitly defined categories, such as welfare/subsidy, eligibility, implementation, funding, reporting, and regulatory obligation. Avoid reducing every policy into a simplistic welfare-versus-compliance binary.
4. Add a profile registry and validate profile IDs/configuration at load time. Keep profile data declarative; do not hard-code separate duplicated pipeline implementations.
5. Wire a profile selector into the Streamlit sidebar and pass the selected profile through analysis calls. Keep the existing diplomacy choice as default.
6. Add contract tests proving that diplomacy output remains stable and each profile selects only its configured categories.

**Exit criteria:** Existing diplomacy tests and representative diplomacy outputs remain unchanged; invalid profile configuration fails clearly; dashboard selection changes the active profile and displayed labels.

---

## Phase 2: Hindi-English Document Ingestion and Language-Aware Preprocessing

**Files:**
- Modify: `preprocessing/preprocessor.py`
- Modify: `scrapers/data_loader.py` and/or add a focused GO ingestion module under `scrapers/`
- Modify: `pipeline.py`
- Test: `tests/test_preprocessing.py`, `tests/test_data_loading.py`, `tests/test_pipeline.py`

1. Extend the input contract to retain `language`, `source_url`, `document_id`, `department`, `document_date`, and extraction-quality metadata without dropping existing corpus fields.
2. Implement GO parsing for the actual pilot source format first. Preserve order number, issuing authority, sections/clauses, page number, and source URL; keep OCR as a separate optional path for scanned PDFs.
3. Replace implicit English-only preprocessing assumptions with a language-aware preprocessing interface. Keep the English path as the default and backward compatible.
4. Benchmark candidate Hindi tokenization/normalization and multilingual embedding options on the labeled pilot sample. Choose based on reproducible preprocessing behavior, installation constraints, license, and measurable performance; do not assume `hi_core_news_sm` exists or is suitable without verifying it.
5. Preserve Hindi Unicode, danda punctuation, numbering, legal abbreviations, and mixed Hindi-English phrases. Add language-specific stopword and phrase handling through the profile, not global English-only sets.
6. Add tests for English regression, Hindi Unicode and tokenization, mixed-script text, empty input, metadata preservation, and parser failure/low extraction quality.

**Exit criteria:** The pipeline processes the pilot corpus in both languages and returns source-anchored text segments; English diplomacy results remain stable; parser/OCR uncertainty is visible and low-quality extractions are not silently treated as valid text.

---

## Phase 3: Validate Profiles and Add the PSU Track Only After the UP Pilot

**Files:**
- Add/update: `evaluation/golden_dataset.py` or profile-scoped evaluation data under `evaluation/`
- Modify: `utils/issue_tagging.py`, `analysis/strategic_shift_enhanced.py`
- Modify: `dashboard/app.py`
- Test: `tests/test_analysis.py`, new focused evaluation tests under `tests/`

1. Build a human-labeled GO evaluation set with document-level and paragraph/clause-level labels. Split by document/source (not random paragraph rows) to reduce leakage.
2. Measure per-category precision, recall, F1, confusion matrix, and coverage; report uncertain/unclassified cases. Establish thresholds after observing a baseline rather than inventing performance claims.
3. Add a profile-specific lexicon editing/versioning format with provenance for each term (definition, source, reviewer, language, effective version). Avoid silent edits to production lexicons.
4. Run error analysis on false positives/negatives and refine lexicons only with recorded evidence and regression tests.
5. Add a `psu_energy` profile as a later milestone: collect public tariff/regulatory/tender documents and define its own schema, labels, and gold set before enabling it in the dashboard.

**Exit criteria:** Each profile displays its evaluation date, data scope, metrics, and limitations; no PSU profile is presented as validated before its corpus and annotation review exist.

---

## Phase 4: Add Privacy Guardrails Before Draft Upload or Embedding

**Files:**
- Modify: `preprocessing/preprocessor.py` or add `preprocessing/pii_redaction.py`
- Modify: upload/analysis workflow in `dashboard/app.py`
- Modify: export and logging paths in `utils/` and `pipeline.py`
- Test: new focused tests under `tests/`, plus `tests/test_preprocessing.py`

1. Add a redaction stage before analysis, logging, export, and any embedding call. Start with deterministic patterns for phone numbers, emails, and supported government-ID formats; mask rather than store raw values in derived artifacts.
2. Treat personal-name detection as probabilistic. Use an evaluated NER option only after Hindi/English validation; display a warning that names and identifiers may be missed, and provide human review before external sharing.
3. Define raw-data retention behavior explicitly. Default to in-memory processing for user-uploaded draft documents; do not persist uploads unless the user opts in and storage behavior is documented.
4. Add tests proving redaction occurs before logs/CSV exports/embeddings and does not corrupt legal section numbers, order IDs, dates, or official department names.
5. Add UI states for redaction count, redaction limitations, and a stop path if extraction/redaction cannot be trusted.

**Exit criteria:** No raw upload text appears in logs or default exports; known test identifiers are masked; limitations and redaction status are visible before analysis results are used.

---

## Phase 5: Build a Human-Reviewed Clause Conflict Screening MVP

**Files:**
- Add: a focused policy clause comparison module under `analysis/` or `utils/`
- Modify: `utils/contradiction_detection.py` only if shared types/helpers are useful; keep existing cross-source scan behavior intact
- Modify: `dashboard/app.py` and, if needed, `dashboard/page_renderers.py`
- Test: new focused clause-audit tests under `tests/`

1. Keep the current cross-source stance heuristic clearly named and documented as a separate research signal.
2. Add a draft GO upload workflow that segments clauses and extracts candidate fields: actor/authority, action/obligation, target, modality (e.g. may/shall), conditions, deadlines, geography, and cited source.
3. Retrieve comparable clauses from the selected profile corpus. Generate candidate conflicts only for explainable patterns (opposite obligations, changed eligibility, conflicting deadlines/authority); return the exact text spans and source URLs/sections.
4. Label results `possible inconsistency for human review`, include the matching rule and uncertainty reason, and allow reviewers to mark false positive/confirmed/needs context with notes.
5. Show affected districts/sectors only when extracted from explicit text or a traceable controlled dictionary. Do not infer district impact from vague semantic similarity.
6. Expose a separate dashboard page for the draft workflow. Never present it as legal advice or a definitive compliance pass/fail.
7. Evaluate on adjudicated conflict and non-conflict clause pairs; report precision/recall and false-positive examples. Tune thresholds for a review-assist tool, not autonomous enforcement.

**Exit criteria:** Every flagged candidate has clause-level evidence and a source link; reviewers can correct/annotate outcomes; no-result and uncertain states are distinct; existing diplomacy contradiction outputs are unchanged.

---

## Phase 6: Calibrated Uncertainty, Source Traceability, and Human Review

**Files:**
- Modify: `utils/evidence_confidence.py`
- Modify: `dashboard/app.py`, `dashboard/page_renderers.py`
- Modify: report/export helpers under `utils/`
- Test: new uncertainty/provenance tests under `tests/`

1. Rename or relabel the existing heuristic confidence score so users do not mistake it for statistical confidence or model probability.
2. For aggregate category trends, calculate bootstrap confidence intervals only where the sampling assumptions and per-year sample counts justify them; show n and warn on sparse years.
3. For classification and conflict screening, report validation metrics and evidence strength separately from statistical confidence intervals.
4. Carry source URL, document ID, page/paragraph/clause anchors through ingestion, analysis, dashboard display, and exported reports.
5. Add reviewer actions for accept/reject/uncertain and capture annotations as a separate versioned artifact, not as silent changes to original source data.

**Exit criteria:** Each displayed claim shows its underlying count/scope and traceable evidence; uncertainty types are clearly distinguished; exports preserve provenance and reviewer decisions.

---

## Phase 7: Public Portfolio Release and Deployment Gate

**Files:** `README.md`, `requirements.txt`, deployment configuration, public sample data, paper/preprint artifacts

1. Prepare a reproducibility package: sanitized sample corpus, source manifest, profile documentation, environment setup, benchmark results, known limitations, and demo script.
2. Review source terms, dataset reuse permissions, personal-data handling, dependency licenses, secrets, and uploaded-document privacy before publishing.
3. Write a research note that distinguishes implemented results from proposed work. Include methods, annotation protocol, evaluation results, limitations, and links to source documents.
4. Select an appropriate preprint venue after checking its current scope, submission requirements, and DOI policy. Do not promise that an arXiv submission automatically provides a DOI; add a DOI badge only after a DOI is actually minted and resolves.
5. Deploy only the sanitized public demo. Verify the hosting platform's current resource, privacy, and cost limits; local embeddings avoid per-call API charges but do not guarantee zero hosting/compute cost.
6. Add the live demo and paper links to the README/About section only after deployment and links are independently verified.

**Exit criteria:** A new user can reproduce the baseline and pilot analysis from documented commands; the public demo contains no private data or secrets; published metrics match the checked-in evaluation artifacts; all external links work.

---

## Recommended Delivery Sequence

1. **MVP foundation:** Phase 0 + Phase 1; retain diplomacy baseline and introduce profile selection.
2. **First differentiator:** Phase 2 + Phase 3 for one public UP GO corpus and Hindi-English processing.
3. **Trust layer:** Phase 4 before enabling document uploads or external embeddings.
4. **Review workflow:** Phase 5, followed by Phase 6 evaluation and uncertainty presentation.
5. **Portfolio release:** Phase 7 after the validation and privacy gates pass.
6. **Later extension:** PSU energy profile only after a separate corpus/annotation/evaluation cycle.

For a solo developer, treat this as a multi-week portfolio project. Do not implement all five proposed upgrades in one branch-sized change. Ship each phase as a small change with tests and an evidence-backed demo checkpoint.

## Project-Level Definition of Done

- Existing diplomacy pipeline and tests remain reproducible.
- The UP GO pilot supports source-linked English and Hindi analysis with documented extraction limitations.
- Profiles are configurable and have separate lexicons, labels, datasets, and evaluation reports.
- PII redaction happens before derived storage, logs, exports, or embeddings, with limitations stated.
- Clause screening produces explainable candidates for human review, not legal conclusions.
- Confidence intervals, heuristic quality scores, and classifier metrics are not conflated.
- Public claims, links, metrics, costs, and publication identifiers are verified before release.
