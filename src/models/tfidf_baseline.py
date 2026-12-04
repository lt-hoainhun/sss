"""TF-IDF + Cosine Similarity simple baseline recommender."""

from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.models.base import BaseRecommender, Recommendation, compute_recency_weights


VIETNAMESE_STOP_WORDS = [
    "và", "là", "của", "các", "những", "trong", "cho", "với", "tại", "khi",
    "đã", "đang", "sẽ", "được", "này", "đó", "một", "từ", "đến", "trên",
    "về", "như", "có", "không", "rằng", "theo", "nhiều", "hơn", "sau", "trước",
]


class TfidfRecommender(BaseRecommender):
    """Mô hình Baseline sử dụng TF-IDF và Cosine Similarity trên hồ sơ đọc có trọng số thời gian."""

    name = "tfidf_baseline"

    def __init__(
        self,
        catalog_df: pd.DataFrame,
        max_features: int = 20000,
        ngram_range: Tuple[int, int] = (1, 2),
        recency_decay: float = 0.85,
    ) -> None:
        super().__init__(catalog_df)
        self.recency_decay = recency_decay
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words=VIETNAMESE_STOP_WORDS,
            token_pattern=r"(?u)\b\w+\b",
            sublinear_tf=True,
        )
        texts = self.catalog_df["text"].fillna("").tolist()
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        # Character n-gram index for resilient partial/fuzzy matching
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=min(15000, max_features),
            sublinear_tf=True,
        )
        self.char_matrix = self.char_vectorizer.fit_transform(texts)

        # Normalized popularity fallback for cold-start users
        clicks = self.catalog_df.get("train_clicks", pd.Series(np.zeros(len(self.catalog_df)))).to_numpy(dtype=np.float32)
        self.popularity_scores = np.log1p(clicks)
        max_pop = float(self.popularity_scores.max()) if len(self.popularity_scores) else 1.0
        if max_pop > 0:
            self.popularity_scores /= max_pop

    def _build_candidate_mask(
        self,
        exclude_ids: Optional[Sequence[str]],
        candidate_ids: Optional[Sequence[str]],
    ) -> np.ndarray:
        if candidate_ids is not None:
            mask = np.zeros(len(self.news_ids), dtype=bool)
            for nid in candidate_ids:
                idx = self.id_to_idx.get(nid)
                if idx is not None:
                    mask[idx] = True
        else:
            mask = np.ones(len(self.news_ids), dtype=bool)

        if exclude_ids:
            for nid in exclude_ids:
                idx = self.id_to_idx.get(nid)
                if idx is not None:
                    mask[idx] = False
        return mask

    def recommend_for_user(
        self,
        history_ids: Sequence[str],
        top_k: int = 10,
        exclude_ids: Optional[Sequence[str]] = None,
        candidate_ids: Optional[Sequence[str]] = None,
        mmr_lambda: Optional[float] = None,
    ) -> List[Recommendation]:
        valid_indices = [self.id_to_idx[nid] for nid in history_ids if nid in self.id_to_idx]
        excluded = set(exclude_ids or []) | set(history_ids)
        mask = self._build_candidate_mask(list(excluded), candidate_ids)
        candidate_idx = np.where(mask)[0]
        if len(candidate_idx) == 0:
            return []

        if not valid_indices:
            # Simple popularity fallback for cold-start users in baseline
            scores = self.popularity_scores[candidate_idx]
            order = np.argsort(-scores)[:top_k]
            return [
                Recommendation(
                    news_id=self.news_ids[int(candidate_idx[i])],
                    score=float(scores[i]),
                    reason="Gợi ý theo độ phổ biến (Baseline khi chưa có lịch sử)",
                )
                for i in order
            ]

        weights = compute_recency_weights(len(valid_indices), decay=self.recency_decay)
        hist_matrix = self.tfidf_matrix[valid_indices]
        user_vec = np.asarray(hist_matrix.T.dot(weights)).reshape(1, -1)
        user_vec = normalize(user_vec, norm="l2")

        cand_scores = np.asarray(self.tfidf_matrix[candidate_idx].dot(user_vec.T)).ravel()
        order = np.argsort(-cand_scores)[:top_k]
        return [
            Recommendation(
                news_id=self.news_ids[int(candidate_idx[i])],
                score=float(cand_scores[i]),
                reason="Khớp từ khóa TF-IDF với lịch sử đọc",
            )
            for i in order
        ]

    def search(self, query: str, top_k: int = 10, allow_fuzzy: bool = False) -> List[Recommendation]:
        if not query.strip():
            return []
        q_vec = self.vectorizer.transform([query])
        scores = self.tfidf_matrix.dot(q_vec.T).toarray().ravel()
        if allow_fuzzy:
            cq_vec = self.char_vectorizer.transform([query])
            char_scores = self.char_matrix.dot(cq_vec.T).toarray().ravel()
            scores = 0.7 * scores + 0.3 * char_scores
        order = np.argsort(-scores)[:top_k]
        return [
            Recommendation(
                news_id=self.news_ids[int(idx)],
                score=float(scores[idx]),
                reason="Khớp từ khóa + gần đúng TF-IDF" if allow_fuzzy else "Khớp từ khóa TF-IDF",
            )
            for idx in order
            if scores[idx] > 0
        ]
