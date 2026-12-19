"""
Tests for preprocessing module
"""

import pandas as pd


class TestPreprocessor:
    """Test the text preprocessor"""

    def test_import(self):
        from preprocessing.preprocessor import Preprocessor
        preprocessor = Preprocessor()
        assert preprocessor is not None

    def test_process_dataframe(self, sample_df):
        from preprocessing.preprocessor import Preprocessor
        preprocessor = Preprocessor()
        result = preprocessor.process_dataframe(sample_df, content_column='content')
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(sample_df)

    def test_phrase_preservation_in_lemmas(self):
        """Multi-token diplomatic phrases should be preserved as single lemma tokens.

        This supports downstream analysis (topics, diagnostics) and prevents compound terms
        like 'joint exercise' from being split into unrelated tokens.
        """

        from preprocessing.preprocessor import Preprocessor

        df = pd.DataFrame(
            {
                "date": ["2020-01-01"],
                "title": ["Test"],
                "location": [""],
                "signatories": [""],
                "content": ["The two sides agreed to conduct a joint exercise in the Indo-Pacific."],
                "source": ["MEA"],
            }
        )
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["year"] = df["date"].dt.year

        processed = Preprocessor().process_dataframe(df, content_column="content")
        lemmas = processed.loc[0, "lemmas"]
        assert isinstance(lemmas, list)
        joined = " ".join(str(x) for x in lemmas).lower()
        # Accept either underscore-merged or concatenated variant depending on tokenization path
        assert ("joint_exercise" in joined) or ("indo_pacific" in joined) or ("indopacific" in joined)

    def test_cleaned_column_created(self, processed_df):
        assert 'cleaned' in processed_df.columns

    def test_lemmas_column_created(self, processed_df):
        assert 'lemmas' in processed_df.columns

    def test_cleaned_not_empty(self, processed_df):
        non_empty = processed_df['cleaned'].apply(lambda x: len(str(x).strip()) > 0).sum()
        assert non_empty == len(processed_df), "Some documents have empty cleaned text"

    def test_preserves_original_columns(self, processed_df):
        for col in ['date', 'title', 'location', 'content', 'source', 'year']:
            assert col in processed_df.columns

    def test_detect_language_identifies_devanagari_text(self):
        from preprocessing.preprocessor import detect_language

        language, ratio = detect_language("उत्तर प्रदेश सरकार ने योजना जारी की।")

        assert language == "hi"
        assert ratio > 0.5

    def test_preprocessor_preserves_hindi_policy_phrases(self):
        from preprocessing.preprocessor import Preprocessor

        text = "उत्तर प्रदेश एमएसएमई नीति के अंतर्गत वित्तीय स्वीकृति जारी हुई।"
        result = Preprocessor(domain_profile="up_state_policy").preprocess_text(text)

        assert result["language"] == "hi"
        assert "उत्तर_प्रदेश_एमएसएमई_नीति" in result["lemmas"]
        assert "वित्तीय_स्वीकृति" in result["lemmas"]

    def test_preprocessor_respects_explicit_language_metadata(self):
        from preprocessing.preprocessor import Preprocessor

        df = pd.DataFrame(
            {
                "content": ["उत्तर प्रदेश योजना"],
                "language": ["hi"],
                "date": ["2026-01-01"],
            }
        )

        result = Preprocessor(domain_profile="up_state_policy").process_dataframe(df)

        assert result.loc[0, "language"] == "hi"

    def test_pii_scrubber_masks_indian_identifiers_contacts_and_reports_counts(self):
        from preprocessing.preprocessor import redact_pii_text

        masked, counts = redact_pii_text(
            "Aadhaar 2345 6789 0124 ref 2345 6789 0123 PAN ABCDE1234F phone +91 9876543210 email user@example.in"
        )

        assert "2345 6789 0124" not in masked
        # Invalid Verhoeff checksum should not be falsely masked as Aadhaar
        assert "2345 6789 0123" in masked
        assert "ABCDE1234F" not in masked
        assert "9876543210" not in masked
        assert "user@example.in" not in masked
        assert counts == {"aadhaar": 1, "pan": 1, "phone": 1, "email": 1}

    def test_hindi_normalization_entities_and_expanded_stopwords(self):
        from preprocessing.preprocessor import Preprocessor, normalize_hindi_text

        assert normalize_hindi_text("क\u093c\u200d") == "क़"
        result = Preprocessor(domain_profile="up_state_policy").preprocess_text(
            "योजना विभाग द्वारा 15 मार्च 2026 को अनुदान जारी किया गया।"
        )
        assert result["language"] == "hi"
        assert "द्वारा" not in result["tokens_no_stopwords"]
        assert "गया" not in result["tokens_no_stopwords"]
        assert any(label == "ORG" for _, label in result["entities"])
        assert any(label == "DATE" for _, label in result["entities"])

    def test_summarize_pii_redactions_omits_zero_and_raw_values(self):
        from preprocessing.pii_redaction import summarize_pii_redactions

        rows = summarize_pii_redactions({"aadhaar": 0, "pan": 2, "phone": 1, "email": 0})
        assert len(rows) == 2
        assert rows[0]["PII Type"] == "PAN"
        assert rows[0]["Count"] == 2

    def test_process_dataframe_masks_source_content_before_returning(self):
        from preprocessing.preprocessor import Preprocessor

        df = pd.DataFrame(
            {
                "content": ["Contact applicant at citizen@example.in or 9876543210."],
                "date": ["2026-01-01"],
            }
        )

        result = Preprocessor().process_dataframe(df)

        assert "citizen@example.in" not in result.loc[0, "content"]
        assert "9876543210" not in result.loc[0, "content"]
        assert result.loc[0, "pii_redaction_count"] == 2
