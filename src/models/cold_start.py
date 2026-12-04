"""Cold-start user strategy combining onboarding topics, query prompts, popularity, and MMR."""

from typing import List, Optional, Sequence

import numpy as np

from src.models.base import Recommendation, mmr_rerank
from src.models.neural_recommender import NeuralContentRecommender


class ColdStartHandler:
    """Handles recommendations for new users without historical interactions."""

    def __init__(
        self,
        recommender: NeuralContentRecommender,
        popularity_weight: float = 0.15,
        mmr_lambda: float = 0.65,
    ) -> None:
        self.recommender = recommender
        self.popularity_weight = popularity_weight
        self.mmr_lambda = mmr_lambda

    def build_cold_start_vector(
        self,
        preferred_categories: Optional[Sequence[str]] = None,
        interest_query: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """Construct a dense preference vector from selected topics and/or free text."""
        components: List[np.ndarray] = []

        if preferred_categories:
            cat_vecs = [
                self.recommender.category_centroids[c]
                for c in preferred_categories
                if c in self.recommender.category_centroids
            ]
            if cat_vecs:
                cat_mean = np.mean(cat_vecs, axis=0)
                norm = float(np.linalg.norm(cat_mean))
                if norm > 1e-12:
                    components.append((cat_mean / norm).astype(np.float32))

        if interest_query and interest_query.strip():
            q_vec = self.recommender.encode_query(interest_query)
            if q_vec is not None:
                components.append(q_vec)

        if not components:
            return None

        combined = np.mean(components, axis=0)
        norm = float(np.linalg.norm(combined))
        return (combined / norm).astype(np.float32) if norm > 1e-12 else None

    def recommend(
        self,
        preferred_categories: Optional[Sequence[str]] = None,
        interest_query: Optional[str] = None,
        top_k: int = 10,
        exclude_ids: Optional[Sequence[str]] = None,
        candidate_ids: Optional[Sequence[str]] = None,
        mmr_lambda: Optional[float] = None,
    ) -> List[Recommendation]:
        """Generate diversified recommendations for a cold-start user."""
        lam = self.mmr_lambda if mmr_lambda is None else mmr_lambda
        pref_vec = self.build_cold_start_vector(
            preferred_categories=preferred_categories,
            interest_query=interest_query,
        )

        if pref_vec is not None:
            topics_label = ", ".join(preferred_categories) if preferred_categories else ""
            if interest_query and topics_label:
                reason = f"Cold-start: Phù hợp chủ đề [{topics_label}] & từ khóa"
            elif interest_query:
                reason = f'Cold-start: Khớp sở thích "{interest_query.strip()}"'
            else:
                reason = f"Cold-start: Phù hợp với chủ đề [{topics_label}]"

            # Restrict or strongly boost selected categories so topic onboarding stays on-topic
            recs = self.recommender.recommend_from_vector(
                query_vec=pref_vec,
                top_k=top_k,
                exclude_ids=exclude_ids,
                candidate_ids=candidate_ids,
                mmr_lambda=lam,
                popularity_blend=self.popularity_weight,
                reason_text=reason,
            )
            if preferred_categories and candidate_ids is None:
                # Re-sort slightly to ensure selected categories surface first when available
                pref_set = {c.lower() for c in preferred_categories}
                cat_map = dict(zip(self.recommender.news_ids, self.recommender.catalog_df["category"].str.lower()))
                in_topic = [r for r in recs if cat_map.get(r.news_id, "") in pref_set]
                out_topic = [r for r in recs if cat_map.get(r.news_id, "") not in pref_set]
                if len(in_topic) < top_k:
                    # Fetch additional in-topic candidates directly so topic selection is respected
                    in_topic_ids = [nid for nid, c in cat_map.items() if c in pref_set]
                    if in_topic_ids:
                        extra = self.recommender.recommend_from_vector(
                            query_vec=pref_vec,
                            top_k=top_k,
                            exclude_ids=exclude_ids,
                            candidate_ids=in_topic_ids,
                            mmr_lambda=lam,
                            popularity_blend=self.popularity_weight,
                            reason_text=reason,
                        )
                        seen = {r.news_id for r in extra}
                        combined = extra + [r for r in out_topic if r.news_id not in seen]
                        return combined[:top_k]
            return recs

        # Pure zero-signal cold start: popularity prior + MMR diversification across topics
        mask = self.recommender._build_candidate_mask(exclude_ids, candidate_ids)
        candidate_idx = np.where(mask)[0]
        if len(candidate_idx) == 0:
            return []

        scores = self.recommender.popularity_scores[candidate_idx]
        chosen = mmr_rerank(
            candidate_indices=candidate_idx,
            relevance_scores=scores,
            item_embeddings=self.recommender.item_embeddings,
            top_k=top_k,
            mmr_lambda=lam,
        )
        idx_to_score = {int(cidx): float(sc) for cidx, sc in zip(candidate_idx, scores)}
        return [
            Recommendation(
                news_id=self.recommender.news_ids[idx],
                score=idx_to_score[idx],
                reason="Cold-start: Tin thịnh hành đa dạng hóa chủ đề",
            )
            for idx in chosen
        ]
