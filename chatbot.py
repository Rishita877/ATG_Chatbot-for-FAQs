import json
import re
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _ensure_nltk_data() -> None:
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
    ]
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


_ensure_nltk_data()
STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = nltk.word_tokenize(text)
    cleaned = [
        LEMMATIZER.lemmatize(tok)
        for tok in tokens
        if tok not in STOP_WORDS and len(tok) > 1
    ]
    return " ".join(cleaned)


class FAQChatbot:
    def __init__(self, faq_path: str = "faqs.json", threshold: float = 0.24):
        raw_faqs = json.loads(Path(faq_path).read_text(encoding="utf-8"))
        self.faqs = raw_faqs
        self.threshold = threshold

        # Map every training doc (question + its patterns) back to its FAQ index
        self._doc_to_faq_idx: list[int] = []
        corpus: list[str] = []

        for idx, item in enumerate(raw_faqs):
            variants = [item["question"], *item.get("patterns", [])]
            for variant in variants:
                processed = preprocess_text(variant)
                if processed:
                    corpus.append(processed)
                    self._doc_to_faq_idx.append(idx)

        self.word_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
        )

        self.word_matrix = self.word_vectorizer.fit_transform(corpus)
        self.char_matrix = self.char_vectorizer.fit_transform(corpus)

    def get_categories(self) -> list[str]:
        return sorted({item.get("category", "General") for item in self.faqs})

    def get_sample_questions(self, limit: int = 4) -> list[str]:
        return [item["question"] for item in self.faqs[:limit]]

    def get_response(self, user_query: str) -> dict:
        processed = preprocess_text(user_query)
        if not processed:
            return {
                "matched": False,
                "answer": "Please type a question related to orders, returns, billing, or your account.",
                "question": None,
                "category": None,
                "score": 0.0,
                "suggestions": self.get_sample_questions(3),
            }

        word_scores = cosine_similarity(
            self.word_vectorizer.transform([processed]), self.word_matrix
        )[0]
        char_scores = cosine_similarity(
            self.char_vectorizer.transform([user_query.lower()]), self.char_matrix
        )[0]

        # Blend word n-grams (meaning) + char n-grams (typos/partial matches)
        combined_doc_scores = 0.75 * word_scores + 0.25 * char_scores

        # Collapse multiple patterns into the highest score per FAQ item
        faq_scores: dict[int, float] = {}
        for doc_idx, score in enumerate(combined_doc_scores):
            faq_idx = self._doc_to_faq_idx[doc_idx]
            if score > faq_scores.get(faq_idx, -1.0):
                faq_scores[faq_idx] = float(score)

        ranked = sorted(faq_scores.items(), key=lambda pair: pair[1], reverse=True)
        best_idx, best_score = ranked[0]
        suggestions = [self.faqs[idx]["question"] for idx, _ in ranked[:3]]

        if best_score < self.threshold:
            return {
                "matched": False,
                "answer": (
                    "I don't have a verified answer for that yet. "
                    "You can contact support@example.com, or try one of these related FAQs:"
                ),
                "question": None,
                "category": None,
                "score": best_score,
                "suggestions": suggestions,
            }

        best_faq = self.faqs[best_idx]
        return {
            "matched": True,
            "answer": best_faq["answer"],
            "question": best_faq["question"],
            "category": best_faq.get("category", "General"),
            "score": best_score,
            "suggestions": suggestions[1:],
        }
