"""
Data Preprocessing Module
Handles text cleaning, tokenization, lemmatization, and entity recognition
"""

import re
import logging
import unicodedata
import pandas as pd
from typing import List, Tuple, Optional, Iterable
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
import nltk
from utils.domain_config import get_domain_profile
from preprocessing.pii_redaction import redact_pii_text

try:
    import spacy
    from spacy.matcher import PhraseMatcher
    SPACY_IMPORT_ERROR = None
except Exception as exc:
    spacy = None
    PhraseMatcher = None
    SPACY_IMPORT_ERROR = exc

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_DEVANAGARI_RANGE = "\u0900-\u097f"
_NUKTA_CANONICAL_MAP = {
    "क\u093c": "क़",
    "ख\u093c": "ख़",
    "ग\u093c": "ग़",
    "ज\u093c": "ज़",
    "ड\u093c": "ड़",
    "ढ\u093c": "ढ़",
    "फ\u093c": "फ़",
    "य\u093c": "य़",
}
_HINDI_STOPWORDS = {
    "और", "के", "में", "है", "हैं", "की", "का", "को", "से", "यह", "इस", "इन", "उस", "उन",
    "एक", "द्वारा", "तथा", "लिए", "पर", "भी", "करने", "हेतु", "एवं", "अथवा", "या", "कि",
    "जो", "जिस", "जिन", "जब", "तब", "तक", "साथ", "बाद", "पहले", "अंतर्गत", "अनुसार",
    "प्रत्येक", "सभी", "कोई", "कुछ", "अधिक", "कम", "बहुत", "था", "थे", "थी", "थीं",
    "हो", "हुए", "हुई", "हुआ", "रहा", "रहे", "रही", "जा", "जाता", "जाती", "जाते",
    "गया", "गई", "गये", "गए", "कर", "करता", "करती", "करते", "किया", "किये", "किए", "की",
    "होने", "होते", "होती", "देने", "दिया", "दी", "लेने", "लिया", "ली", "संबद्ध",
    "संबंधित", "उक्त", "यथा", "तथैव", "प्रति", "व", "ही", "तो", "ने", "में", "वे", "ये",
    "हम", "आप", "वे", "अपना", "अपनी", "अपने", "उसे", "उन्हें", "इसे", "इन्हें",
}
_HINDI_SUFFIXES = ("ियों", "िया", "ियाँ", "ों", "ें", "एं", "याँ", "ना", "ने", "नी")
_HINDI_DATE_PATTERN = re.compile(
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}\b|\b\d{1,2}\s+(?:जनवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|सितम्बर|अक्टूबर|नवंबर|नवम्बर|दिसंबर|दिसम्बर)\s+\d{4}\b"
)
_HINDI_DEPT_PATTERN = re.compile(
    r"(?:[\u0900-\u097f]+\s+){0,3}(?:विभाग|निगम|आयोग|परिषद|मंत्रालय|निदेशालय)"
)


def normalize_hindi_text(text: str) -> str:
    """Apply Unicode NFC, nukta canonicalization, and zero-width cleanup for Hindi text."""
    normalized = unicodedata.normalize("NFC", str(text or ""))
    for decomposed, composed in _NUKTA_CANONICAL_MAP.items():
        normalized = normalized.replace(decomposed, composed)
    normalized = normalized.replace("\u200c", "").replace("\u200d", "")
    normalized = re.sub(r"\s*।\s*", "। ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _stem_hindi_token(token: str) -> str:
    """Light suffix stripping for Hindi tokens while preserving merged compound phrases."""
    if "_" in token or not re.search(f"[{_DEVANAGARI_RANGE}]", token):
        return token
    for suffix in _HINDI_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def _extract_hindi_policy_entities(text: str) -> List[Tuple[str, str]]:
    """Regex baseline for Hindi dates and government departments/agencies."""
    entities: List[Tuple[str, str]] = []
    seen = set()
    for match in _HINDI_DEPT_PATTERN.finditer(text):
        value = match.group(0).strip()
        if value and (value, "ORG") not in seen:
            seen.add((value, "ORG"))
            entities.append((value, "ORG"))
    for match in _HINDI_DATE_PATTERN.finditer(text):
        value = match.group(0).strip()
        if value and (value, "DATE") not in seen:
            seen.add((value, "DATE"))
            entities.append((value, "DATE"))
    return entities


def detect_language(text: str, threshold: float = 0.25) -> Tuple[str, float]:
    """Detect Hindi by Devanagari-letter share; otherwise use the English path."""
    letters = [character for character in str(text or "") if character.isalpha()]
    if not letters:
        return "en", 0.0
    devanagari_count = sum(
        "DEVANAGARI" in unicodedata.name(character, "")
        for character in letters
    )
    ratio = devanagari_count / len(letters)
    return ("hi" if ratio >= threshold else "en"), ratio


def _hindi_tokens(text: str, phrase_terms: Iterable[str]) -> List[str]:
    """Normalize and tokenize Unicode Hindi text, merging configured policy phrases."""
    normalized = normalize_hindi_text(text).lower()
    for phrase in sorted(phrase_terms, key=len, reverse=True):
        clean_phrase = normalize_hindi_text(phrase).lower()
        if not clean_phrase or not re.search(f"[{_DEVANAGARI_RANGE}]", clean_phrase):
            continue
        pattern = r"(?<!\w)" + r"\s+".join(re.escape(part) for part in clean_phrase.split()) + r"(?!\w)"
        normalized = re.sub(pattern, clean_phrase.replace(" ", "_"), normalized)
    return re.findall(
        rf"[{_DEVANAGARI_RANGE}]+(?:_[{_DEVANAGARI_RANGE}]+)*|[a-z0-9]+(?:_[a-z0-9]+)*",
        normalized,
    )

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class TextCleaner:
    """Clean raw diplomatic text"""
    
    @staticmethod
    def remove_html_tags(text: str) -> str:
        """Remove HTML tags from text"""
        clean = re.compile('<.*?>')
        return re.sub(clean, '', text)
    
    @staticmethod
    def remove_boilerplate(text: str) -> str:
        """Remove common diplomatic boilerplate"""
        boilerplate_patterns = [
            r'(?i)honorable|excellency|your (?:excellency|honor)',
            r'(?i)without prejudice',
            r'(?i)sincerely yours',
            r'(?i)regards',
            r'(?i)respectfully'
        ]
        
        for pattern in boilerplate_patterns:
            text = re.sub(pattern, '', text)
        
        return text
    
    @staticmethod
    def remove_headers_footers(text: str) -> str:
        """Remove headers, footers, and page numbers"""
        # Remove page breaks and excessive whitespace
        text = re.sub(r'\n\s*\n', '\n', text)
        text = re.sub(r'Page \d+|p\. \d+|\[\d+\]', '', text)
        return text
    
    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """Normalize whitespace"""
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Apply all cleaning operations"""
        if not isinstance(text, str):
            return ""
        
        text = TextCleaner.remove_html_tags(text)
        text = TextCleaner.remove_boilerplate(text)
        text = TextCleaner.remove_headers_footers(text)
        text = TextCleaner.normalize_whitespace(text)
        
        return text


class Tokenizer:
    """Tokenize and process text"""
    
    def __init__(self, phrase_terms: Optional[Iterable[str]] = None):
        self.nlp = None
        self.multi_nlp = None
        self.phrase_terms = [str(t).strip() for t in (phrase_terms or []) if str(t).strip()]
        self._phrase_matcher = None
        if spacy is None:
            logger.warning(
                "SpaCy import unavailable. Falling back to NLTK tokenization/lemmatization-free mode. "
                f"Reason: {SPACY_IMPORT_ERROR}"
            )
        else:
            try:
                self.nlp = spacy.load("en_core_web_sm")
                self._phrase_matcher = self._build_phrase_matcher(self.phrase_terms)
            except Exception as exc:
                logger.warning(
                    "SpaCy model/runtime not available. Falling back to NLTK tokenization mode. "
                    f"Reason: {exc}. Install model with: python -m spacy download en_core_web_sm"
                )
            try:
                self.multi_nlp = spacy.load("xx_ent_wiki_sm")
            except Exception:
                self.multi_nlp = None
        
        self.stop_words = set(stopwords.words('english'))
        
        # Add diplomatic-specific stop words
        self.diplomatic_stopwords = {
            'shall', 'will', 'may', 'must', 'considering', 'noting',
            'recognizing', 'reaffirming', 'expressing', 'emphasizing'
        }
        
        self.stop_words.update(self.diplomatic_stopwords)

    @staticmethod
    def _norm(text: str) -> str:
        return re.sub(r"\s+", " ", str(text or "").strip().lower())

    @staticmethod
    def _term_variants(term: str) -> List[str]:
        base = Tokenizer._norm(term)
        if not base:
            return []
        variants = {base, base.replace("-", " ")}
        if " " in base:
            variants.add(base.replace(" ", ""))
        out = []
        seen = set()
        for v in variants:
            v2 = re.sub(r"\s+", " ", v).strip()
            if v2 and v2 not in seen:
                seen.add(v2)
                out.append(v2)
        return out

    def _build_phrase_matcher(self, terms: List[str]):
        if self.nlp is None or PhraseMatcher is None or not terms:
            return None

        matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        patterns = []
        for t in terms:
            for v in self._term_variants(t):
                if " " not in v:
                    continue
                try:
                    patterns.append(self.nlp.make_doc(v))
                except Exception:
                    continue
        if patterns:
            matcher.add("PHRASE", patterns)
        return matcher

    def _merge_phrases(self, doc):
        """Merge matched phrase spans into single tokens with underscore lemma."""
        if self._phrase_matcher is None:
            return doc

        matches = list(self._phrase_matcher(doc))
        if not matches:
            return doc

        spans = sorted({doc[start:end] for _, start, end in matches}, key=lambda s: (-(s.end - s.start), s.start))

        with doc.retokenize() as retok:
            for span in spans:
                if span.start >= span.end:
                    continue
                merged = self._norm(span.text).replace(" ", "_")
                try:
                    retok.merge(span, attrs={"LEMMA": merged, "ORTH": merged})
                except Exception:
                    continue
        return doc
    
    def sentence_tokenize(self, text: str) -> List[str]:
        """Split text into sentences"""
        return sent_tokenize(text)
    
    def word_tokenize(self, text: str) -> List[str]:
        """Tokenize text into words"""
        tokens = word_tokenize(text.lower())
        return tokens
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Remove stopwords from token list"""
        return [token for token in tokens if token not in self.stop_words and len(token) > 2]
    
    def lemmatize(self, text: str) -> List[str]:
        """Lemmatize text using spaCy"""
        if not self.nlp:
            out_text = str(text or "")
            lowered = out_text.lower()
            for t in self.phrase_terms:
                for v in self._term_variants(t):
                    if not v or " " not in v:
                        continue
                    if v in lowered:
                        out_text = re.sub(re.escape(v), v.replace(" ", "_"), out_text, flags=re.IGNORECASE)
                        lowered = out_text.lower()
            return self.word_tokenize(out_text)
        
        doc = self.nlp(str(text or "").lower())
        doc = self._merge_phrases(doc)
        lemmas = [token.lemma_ for token in doc if not token.is_punct]
        return lemmas
    
    def named_entity_recognition(self, text: str) -> List[Tuple[str, str]]:
        """Extract named entities"""
        if not self.nlp:
            return []
        
        doc = self.nlp(text)
        entities = [(ent.text, ent.label_) for ent in doc.ents]
        return entities


class Preprocessor:
    """Main preprocessing pipeline"""
    
    def __init__(
        self,
        phrase_terms: Optional[Iterable[str]] = None,
        domain_profile: str = "diplomacy",
        redact_pii: bool = True,
    ):
        self.cleaner = TextCleaner()
        self.domain_profile = get_domain_profile(domain_profile)
        self.redact_pii = redact_pii
        profile_phrases = self.domain_profile.get("hindi_phrase_terms", [])

        # Default phrase terms: strategic-shift lexicons (helps preserve Indo-Pacific, joint exercise, yen loan, etc.)
        if phrase_terms is None:
            try:
                from analysis.strategic_shift_enhanced import LexiconDefinitions

                phrase_terms = sorted(
                    set(LexiconDefinitions.ECONOMIC_LEXICON)
                    | set(LexiconDefinitions.SECURITY_LEXICON)
                    | set(profile_phrases)
                )
            except Exception:
                phrase_terms = profile_phrases

        self.tokenizer = Tokenizer(phrase_terms=phrase_terms)
    
    def preprocess_text(
        self,
        text: str,
        language: Optional[str] = None,
        redact_pii: Optional[bool] = None,
    ) -> dict:
        """
        Full preprocessing pipeline
        
        Returns:
            Dictionary with cleaned text, tokens, lemmas, and entities
        """
        if not isinstance(text, str) or len(text) == 0:
            return {
                'original': text,
                'cleaned': '',
                'sentences': [],
                'tokens': [],
                'tokens_no_stopwords': [],
                'lemmas': [],
                'entities': [],
                'language': language or 'en',
                'language_confidence': 0.0,
                'pii_redaction_count': 0,
            }

        should_redact = self.redact_pii if redact_pii is None else redact_pii
        if should_redact:
            safe_text, redaction_counts = redact_pii_text(text)
        else:
            safe_text, redaction_counts = text, {}
        
        # Clean text
        cleaned = self.cleaner.clean_text(safe_text)

        if language and language.lower() not in {"auto", ""}:
            detected_language = "hi" if language.lower() in {"hi", "hin", "hindi"} else "en"
            language_confidence = 1.0
        else:
            detected_language, language_confidence = detect_language(cleaned)

        if detected_language == "hi":
            cleaned = normalize_hindi_text(cleaned)
            tokens = _hindi_tokens(cleaned, self.domain_profile.get("hindi_phrase_terms", []))
            tokens_filtered = [
                token for token in tokens if token not in _HINDI_STOPWORDS and len(token) > 1
            ]
            lemmas = [_stem_hindi_token(token) for token in tokens]
            sentences = [
                sentence.strip()
                for sentence in re.split(r"(?<=[।!?])\s*", cleaned)
                if sentence.strip()
            ]
            if self.tokenizer.multi_nlp is not None:
                doc = self.tokenizer.multi_nlp(cleaned)
                entities = [(ent.text, ent.label_) for ent in doc.ents]
            else:
                entities = []
            for ent in _extract_hindi_policy_entities(cleaned):
                if ent not in entities:
                    entities.append(ent)
        else:
            sentences = self.tokenizer.sentence_tokenize(cleaned)
            tokens = self.tokenizer.word_tokenize(cleaned)
            tokens_filtered = self.tokenizer.remove_stopwords(tokens)
            lemmas = self.tokenizer.lemmatize(cleaned)
            entities = self.tokenizer.named_entity_recognition(safe_text)
        
        return {
            'original': safe_text[:100] + '...' if len(safe_text) > 100 else safe_text,
            'cleaned': cleaned,
            'language': detected_language,
            'language_confidence': language_confidence,
            'pii_redaction_count': sum(redaction_counts.values()),
            'pii_redaction_breakdown': redaction_counts,
            'sentences': sentences,
            'tokens': tokens,
            'tokens_no_stopwords': tokens_filtered,
            'lemmas': lemmas,
            'entities': entities
        }
    
    def process_dataframe(self, df: pd.DataFrame, content_column: str = 'content') -> pd.DataFrame:
        """
        Process all documents in a DataFrame
        
        Args:
            df: DataFrame with documents
            content_column: Column name containing text to process
        
        Returns:
            DataFrame with added processed columns
        """
        logger.info(f"Processing {len(df)} documents...")
        
        processed_data = []
        working_df = df.copy()
        redaction_counts = [0] * len(working_df)
        if self.redact_pii:
            masked_values = []
            for idx, text in enumerate(working_df[content_column]):
                masked, counts = redact_pii_text(text)
                masked_values.append(masked)
                redaction_counts[idx] = sum(counts.values())
            working_df[content_column] = masked_values

        language_values = working_df["language"] if "language" in working_df.columns else [None] * len(working_df)
        for idx, (text, language) in enumerate(zip(working_df[content_column], language_values, strict=False)):
            if (idx + 1) % max(1, len(df) // 5) == 0 or idx == 0:
                logger.info(f"Processed {idx + 1}/{len(df)} documents")
            
            processed = self.preprocess_text(text, language=language, redact_pii=False)
            processed["pii_redaction_count"] = redaction_counts[idx]
            processed_data.append(processed)
        
        logger.info(f"Processed {len(df)}/{len(df)} documents - Processing complete")
        
        processed_df = pd.DataFrame(processed_data)
        
        # Combine with original dataframe, avoiding duplicate columns
        cols_to_keep = [c for c in working_df.columns if c not in processed_df.columns]
        result = pd.concat([working_df[cols_to_keep].reset_index(drop=True), processed_df], axis=1)
        
        return result


def main():
    """Test preprocessing"""
    test_text = """
    The Government of India and the Government of Japan, reaffirming their commitment
    to the Indo-Pacific region and recognizing the importance of maritime security,
    have decided to enhance cooperation in defense and strategic matters. Both nations
    express their dedication to the Quad and multilateral cooperation frameworks.
    """
    
    preprocessor = Preprocessor()
    result = preprocessor.preprocess_text(test_text)
    
    print("Cleaned text:", result['cleaned'][:100])
    print("Tokens:", result['tokens'][:10])
    print("Lemmas:", result['lemmas'][:10])
    print("Entities:", result['entities'])


if __name__ == "__main__":
    main()
