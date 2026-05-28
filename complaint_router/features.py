from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from complaint_router.schemas import ComplaintRecord


TOKEN_RE = re.compile(r"[\w]+", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def word_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize_text(text))


def char_ngrams(text: str, min_n: int = 3, max_n: int = 5) -> list[str]:
    cleaned = normalize_text(text)
    grams: list[str] = []
    for token in TOKEN_RE.findall(cleaned):
        padded = f" {token} "
        for n in range(min_n, max_n + 1):
            grams.extend(padded[i : i + n] for i in range(max(0, len(padded) - n + 1)))
    return grams


def media_feature_vector(complaint: ComplaintRecord) -> np.ndarray:
    audio_count = sum(1 for item in complaint.attachments if item.media_type.value == "audio")
    video_count = sum(1 for item in complaint.attachments if item.media_type.value == "video")
    duration = sum(item.duration_seconds or 0.0 for item in complaint.attachments)
    transcript_chars = sum(len(item.transcript) for item in complaint.attachments)
    channel_phone = 1.0 if complaint.channel == "phone" else 0.0
    return np.array(
        [
            float(audio_count),
            float(video_count),
            math.log1p(duration),
            math.log1p(transcript_chars),
            channel_phone,
        ],
        dtype=float,
    )


class TfidfVectorizerLite:
    def __init__(self, max_features: int = 2500, min_df: int = 2) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.vocabulary_: dict[str, int] = {}
        self.idf_: np.ndarray | None = None

    def _analyze(self, text: str) -> list[str]:
        tokens = [f"w:{token}" for token in word_tokens(text)]
        grams = [f"c:{gram}" for gram in char_ngrams(text)]
        return tokens + grams

    def fit(self, texts: list[str]) -> "TfidfVectorizerLite":
        doc_freq: Counter[str] = Counter()
        term_freq: Counter[str] = Counter()
        for text in texts:
            features = self._analyze(text)
            term_freq.update(features)
            doc_freq.update(set(features))

        candidates = [
            token for token, df in doc_freq.items() if df >= self.min_df
        ]
        candidates.sort(key=lambda token: (doc_freq[token], term_freq[token], token), reverse=True)
        selected = candidates[: self.max_features]
        self.vocabulary_ = {token: index for index, token in enumerate(selected)}

        n_docs = max(len(texts), 1)
        self.idf_ = np.array(
            [math.log((1 + n_docs) / (1 + doc_freq[token])) + 1.0 for token in selected],
            dtype=float,
        )
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        if self.idf_ is None:
            raise RuntimeError("vectorizer must be fitted before transform")
        matrix = np.zeros((len(texts), len(self.vocabulary_)), dtype=float)
        for row_index, text in enumerate(texts):
            counts: Counter[str] = Counter(self._analyze(text))
            if not counts:
                continue
            total = sum(counts.values())
            for token, count in counts.items():
                col_index = self.vocabulary_.get(token)
                if col_index is not None:
                    matrix[row_index, col_index] = (count / total) * self.idf_[col_index]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-12)

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        return self.fit(texts).transform(texts)


class FeaturePipeline:
    def __init__(self, max_features: int = 2500, min_df: int = 2) -> None:
        self.vectorizer = TfidfVectorizerLite(max_features=max_features, min_df=min_df)

    def fit(self, complaints: list[ComplaintRecord]) -> "FeaturePipeline":
        self.vectorizer.fit([complaint.combined_text for complaint in complaints])
        return self

    def text_matrix(self, complaints: list[ComplaintRecord]) -> np.ndarray:
        return self.vectorizer.transform([complaint.combined_text for complaint in complaints])

    def transform(self, complaints: list[ComplaintRecord]) -> np.ndarray:
        text_features = self.text_matrix(complaints)
        media_features = np.vstack([media_feature_vector(item) for item in complaints])
        return np.hstack([text_features, media_features])
