"""Pydantic schemas for the Search-and-Recommend FastAPI endpoints."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ArticleCard(BaseModel):
    news_id: str
    title: str
    abstract: str
    category: str
    subcategory: str
    score: float
    reason: str
    train_clicks: int = 0
    url: str = ""


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=300)
    top_k: int = Field(9, ge=1, le=30)
    model_type: str = Field("transformer", pattern="^(transformer|baseline)$")
    search_scope: str = Field("hybrid", pattern="^(catalog|live|hybrid)$")


class RecommendUserRequest(BaseModel):
    user_id: str
    top_k: int = Field(9, ge=1, le=30)
    model_type: str = Field("transformer", pattern="^(transformer|baseline)$")
    mmr_lambda: float = Field(0.70, ge=0.0, le=1.0)


class ColdStartRequest(BaseModel):
    preferred_categories: List[str] = Field(default_factory=list)
    interest_query: Optional[str] = ""
    top_k: int = Field(9, ge=1, le=30)
    mmr_lambda: float = Field(0.65, ge=0.0, le=1.0)


class AddArticleRequest(BaseModel):
    title: str = Field(..., min_length=3, max_length=250)
    abstract: str = Field(..., min_length=5, max_length=1000)
    category: str = Field(..., min_length=2, max_length=60)
    subcategory: str = Field("general", max_length=60)


class FeedResponse(BaseModel):
    mode: str
    model_used: str
    latency_ms: float
    intra_list_diversity: float
    items: List[ArticleCard]
    history: List[ArticleCard] = Field(default_factory=list)


class UserOption(BaseModel):
    user_id: str
    label: str
    history_count: int
    top_categories: List[str]


class AddHistoryRequest(BaseModel):
    news_id: str


class ArticleDetailResponse(BaseModel):
    article: ArticleCard
    paragraphs: List[str]
    related_items: List[ArticleCard] = Field(default_factory=list)
    fetched_from_web: bool = False


class SystemStatusResponse(BaseModel):
    dataset_mode: str
    encoder_name: str
    catalog_size: int
    categories: List[str]
    live_query_encoder: bool
    metrics_available: bool
    metrics_summary: Dict[str, Any] = Field(default_factory=dict)
