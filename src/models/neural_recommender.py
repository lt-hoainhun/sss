"""Main model: Transformer Sentence Embeddings + Weighted User Profile + MMR Diversity."""

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.models.base import (
    BaseRecommender,
    Recommendation,
    compute_recency_weights,
    mmr_rerank,
)
from src.models.embedding_encoder import SentenceEmbeddingEncoder


class NeuralContentRecommender(BaseRecommender):
    """Content-based recommender powered by dense Transformer sentence embeddings."""

    name = "transformer_embeddings"

    def __init__(
        self,
        catalog_df: pd.DataFrame,
        item_embeddings: np.ndarray,
        encoder: Optional[SentenceEmbeddingEncoder] = None,
        recency_decay: float = 0.85,
        default_mmr_lambda: float = 0.70,
        popularity_weight: float = 0.15,
    ) -> None:
        super().__init__(catalog_df)
        if len(item_embeddings) != len(self.catalog_df):
            raise ValueError(
                f"Embedding rows ({len(item_embeddings)}) must match catalog rows ({len(self.catalog_df)})."
            )
        # Ensure unit L2 norm for exact cosine similarity via dot product
        norms = np.linalg.norm(item_embeddings, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)
        self.item_embeddings = (item_embeddings / norms).astype(np.float32)

        self.encoder = encoder
        self.recency_decay = recency_decay
        self.default_mmr_lambda = default_mmr_lambda
        self.popularity_weight = popularity_weight

        clicks = self.catalog_df.get("train_clicks", pd.Series(np.zeros(len(self.catalog_df)))).to_numpy(dtype=np.float32)
        pop = np.log1p(clicks)
        max_pop = float(pop.max()) if len(pop) else 1.0
        self.popularity_scores = (pop / max_pop) if max_pop > 0 else pop

        # Precompute category centroids for topic-based cold-start onboarding
        self.category_centroids: Dict[str, np.ndarray] = {}
        for cat, group in self.catalog_df.groupby("category"):
            idxs = group.index.to_numpy()
            centroid = self.item_embeddings[idxs].mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 1e-12:
                self.category_centroids[str(cat)] = (centroid / norm).astype(np.float32)

    def build_user_profile(self, history_ids: Sequence[str]) -> Optional[np.ndarray]:
        """Aggregate user history embeddings using recency-weighted averaging."""
        valid_indices = [self.id_to_idx[nid] for nid in history_ids if nid in self.id_to_idx]
        if not valid_indices:
            return None

        weights = compute_recency_weights(len(valid_indices), decay=self.recency_decay)
        hist_emb = self.item_embeddings[valid_indices]
        profile = (hist_emb * weights[:, None]).sum(axis=0)
        norm = float(np.linalg.norm(profile))
        if norm <= 1e-12:
            return None
        return (profile / norm).astype(np.float32)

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

    def recommend_from_vector(
        self,
        query_vec: np.ndarray,
        top_k: int = 10,
        exclude_ids: Optional[Sequence[str]] = None,
        candidate_ids: Optional[Sequence[str]] = None,
        mmr_lambda: Optional[float] = None,
        popularity_blend: float = 0.0,
        reason_text: str = "Semantic match",
    ) -> List[Recommendation]:
        """Rank catalog items against an arbitrary L2-normalized profile/query vector."""
        mask = self._build_candidate_mask(exclude_ids, candidate_ids)
        candidate_idx = np.where(mask)[0]
        if len(candidate_idx) == 0:
            return []

        norm = float(np.linalg.norm(query_vec))
        unit_vec = (query_vec / norm).astype(np.float32) if norm > 1e-12 else query_vec.astype(np.float32)

        sim_scores = self.item_embeddings[candidate_idx] @ unit_vec
        if popularity_blend > 0:
            scores = (1.0 - popularity_blend) * sim_scores + popularity_blend * self.popularity_scores[candidate_idx]
        else:
            scores = sim_scores

        lam = self.default_mmr_lambda if mmr_lambda is None else mmr_lambda
        chosen_indices = mmr_rerank(
            candidate_indices=candidate_idx,
            relevance_scores=scores,
            item_embeddings=self.item_embeddings,
            top_k=top_k,
            mmr_lambda=lam,
        )

        # Map chosen indices back to their computed scores
        idx_to_score = {int(cidx): float(sc) for cidx, sc in zip(candidate_idx, scores)}
        return [
            Recommendation(
                news_id=self.news_ids[idx],
                score=idx_to_score[idx],
                reason=reason_text,
            )
            for idx in chosen_indices
        ]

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
        profile = self.build_user_profile(history_ids)

        if profile is None:
            # Delegate zero-history cold-start fallback using popularity + diversity
            mask = self._build_candidate_mask(list(excluded), candidate_ids)
            candidate_idx = np.where(mask)[0]
            if len(candidate_idx) == 0:
                return []
            scores = self.popularity_scores[candidate_idx]
            lam = self.default_mmr_lambda if mmr_lambda is None else mmr_lambda
            chosen = mmr_rerank(candidate_idx, scores, self.item_embeddings, top_k=top_k, mmr_lambda=lam)
            idx_to_score = {int(cidx): float(sc) for cidx, sc in zip(candidate_idx, scores)}
            return [
                Recommendation(
                    news_id=self.news_ids[idx],
                    score=idx_to_score[idx],
                    reason="Cold-start: Tin phổ biến được đa dạng hóa chủ đề",
                )
                for idx in chosen
            ]

        recs = self.recommend_from_vector(
            query_vec=profile,
            top_k=top_k,
            exclude_ids=list(excluded),
            candidate_ids=candidate_ids,
            mmr_lambda=mmr_lambda,
            popularity_blend=0.0,
        )

        # Attach item-level explanation referencing the closest history article
        hist_emb = self.item_embeddings[valid_indices]
        hist_titles = self.catalog_df.iloc[valid_indices]["title"].tolist()
        for rec in recs:
            rec_idx = self.id_to_idx[rec.news_id]
            sims = hist_emb @ self.item_embeddings[rec_idx]
            best_pos = int(np.argmax(sims))
            anchor_title = hist_titles[best_pos]
            if len(anchor_title) > 65:
                anchor_title = anchor_title[:62] + "..."
            rec.reason = f'Liên quan đến bài bạn đã đọc: "{anchor_title}"'
        return recs

    def encode_query(self, query: str) -> Optional[np.ndarray]:
        """Encode free-text query using Transformer encoder (or lexical centroid fallback)."""
        clean = query.strip()
        if not clean:
            return None
        if self.encoder is not None:
            vec = self.encoder.encode_texts([clean], batch_size=1, show_progress=False)[0]
            return vec
        return None

    def search(self, query: str, top_k: int = 10) -> List[Recommendation]:
        """Semantic search over the article catalog."""
        q_vec = self.encode_query(query)
        if q_vec is None:
            return []
        return self.recommend_from_vector(
            query_vec=q_vec,
            top_k=top_k,
            mmr_lambda=1.0,  # Pure relevance for explicit search queries
            reason_text=f'Khớp ngữ nghĩa với "{query.strip()}"',
        )

    def add_new_item(
        self,
        news_id: str,
        title: str,
        abstract: str,
        category: str,
        subcategory: str = "",
    ) -> bool:
        """Item Cold-Start: encode an unseen article into the catalog index on the fly."""
        if news_id in self.id_to_idx or self.encoder is None:
            return False
        text = f"[{category} - {subcategory}] {title} {abstract}".strip()
        emb = self.encoder.encode_texts([text], batch_size=1, show_progress=False)[0]
        new_row = pd.DataFrame(
            [
                {
                    "news_id": news_id,
                    "category": category,
                    "subcategory": subcategory,
                    "title": title,
                    "abstract": abstract,
                    "url": "",
                    "text": text,
                    "train_clicks": 0,
                }
            ]
        )
        self.catalog_df = pd.concat([self.catalog_df, new_row], ignore_index=True)
        self.news_ids.append(news_id)
        self.id_to_idx[news_id] = len(self.news_ids) - 1
        self.item_embeddings = np.vstack([self.item_embeddings, emb[None, :]]).astype(np.float32)
        self.popularity_scores = np.append(self.popularity_scores, np.float32(0.0))
        return True
