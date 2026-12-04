"""Integration and unit tests for preprocessing, models, cold start, and FastAPI app."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import BertConfig, BertModel, BertTokenizerFast

from src.api.app import create_app
from src.api.schemas import (
    AddArticleRequest,
    AddHistoryRequest,
    ColdStartRequest,
    RecommendUserRequest,
    SearchRequest,
)
from src.config import load_config
from src.data.live_search import parse_google_news_rss
from src.data.preprocess import preprocess_mind_small
from src.data.sample_data import load_sample_catalog_and_embeddings
from src.evaluation.error_analysis import generate_error_analysis
from src.evaluation.evaluator import run_benchmark
from src.models.cold_start import ColdStartHandler
from src.models.embedding_encoder import SentenceEmbeddingEncoder
from src.models.neural_recommender import NeuralContentRecommender
from src.models.tfidf_baseline import TfidfRecommender


def _build_local_tiny_hf_model(model_dir: Path) -> Path:
    """Create a tiny local Hugging Face BertModel + FastTokenizer without network access."""
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "ai": 4,
        "chips": 5,
        "finance": 6,
        "stocks": 7,
        "basketball": 8,
        "solar": 9,
        "news": 10,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    fast_tok = BertTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]")
    fast_tok.save_pretrained(model_dir)

    cfg = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
    )
    model = BertModel(cfg)
    model.save_pretrained(model_dir)
    return model_dir


def test_sentence_embedding_encoder_local_hf(tmp_path: Path) -> None:
    model_dir = _build_local_tiny_hf_model(tmp_path / "tiny_bert")
    encoder = SentenceEmbeddingEncoder(model_name=str(model_dir), max_length=16, device="cpu", local_files_only=True)
    vecs = encoder.encode_texts(["ai chips news", "finance stocks"], batch_size=2)
    assert vecs.shape == (2, 16)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_preprocess_mind_small_leakage_free(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    (raw / "train").mkdir(parents=True)
    (raw / "dev").mkdir(parents=True)

    news_rows = [
        ("N1", "technology", "ai", "AI Chip Boom", "Semiconductor demand rises", "http://x/1", "[]", "[]"),
        ("N2", "technology", "software", "Cloud Security", "Zero trust grows", "http://x/2", "[]", "[]"),
        ("N3", "finance", "markets", "Rates Steady", "Central bank holds rates", "http://x/3", "[]", "[]"),
        ("N4", "sports", "nba", "Playoff Tactics", "Three point shooting surges", "http://x/4", "[]", "[]"),
        ("N5", "science", "solar", "Solar Efficiency", "Perovskite cells improve", "http://x/5", "[]", "[]"),
    ]
    news_tsv = "\n".join("\t".join(r) for r in news_rows) + "\n"
    (raw / "train" / "news.tsv").write_text(news_tsv, encoding="utf-8")
    (raw / "dev" / "news.tsv").write_text(news_tsv, encoding="utf-8")

    train_beh = "1\tU1\t11/10/2019 09:00:00 AM\tN1 N2\tN3-1 N4-0\n"
    dev_beh = (
        "1\tU1\t11/15/2019 09:00:00 AM\tN1 N2 N3\tN4-1 N5-0\n"
        "2\tU2\t11/15/2019 10:00:00 AM\t\tN1-1 N3-0\n"
        "3\tU1\t11/15/2019 11:00:00 AM\tN1 N2 N3\tN5-1 N4-0\n"
    )
    (raw / "train" / "behaviors.tsv").write_text(train_beh, encoding="utf-8")
    (raw / "dev" / "behaviors.tsv").write_text(dev_beh, encoding="utf-8")

    processed = tmp_path / "processed"
    stats = preprocess_mind_small(
        raw_dir=raw,
        processed_dir=processed,
        max_catalog_items=100,
        min_user_history=2,
        val_ratio=0.5,
    )
    assert stats["catalog_items"] == 5
    assert (processed / "catalog.csv").exists()
    assert (processed / "splits.json").exists()


def test_models_and_mmr_diversity() -> None:
    df, emb, users = load_sample_catalog_and_embeddings()
    baseline = TfidfRecommender(df)
    neural = NeuralContentRecommender(df, emb, default_mmr_lambda=0.5)
    cold = ColdStartHandler(neural, popularity_weight=0.15, mmr_lambda=0.6)

    hist = users[0]["history"]
    b_recs = baseline.recommend_for_user(hist, top_k=5)
    n_recs = neural.recommend_for_user(hist, top_k=5, mmr_lambda=0.5)

    assert len(b_recs) == 5
    assert len(n_recs) == 5
    assert all(r.news_id not in hist for r in n_recs)
    assert any("Related to your read" in r.reason for r in n_recs)

    cold_recs = cold.recommend(preferred_categories=["technology", "science"], top_k=5)
    assert len(cold_recs) == 5
    assert "Cold-start" in cold_recs[0].reason


def test_fastapi_routes_and_openapi() -> None:
    app = create_app()
    openapi = app.openapi()
    for path in ["/", "/api/status", "/api/users", "/api/recommend", "/api/cold-start", "/api/search", "/api/items"]:
        if path != "/":
            assert path in openapi["paths"]

    endpoints = {getattr(r, "path", None): getattr(r, "endpoint", None) for r in app.routes}

    status_data = endpoints["/api/status"]()
    assert status_data.catalog_size > 0

    users = endpoints["/api/users"]()
    assert len(users) > 0

    rec_data = endpoints["/api/recommend"](
        RecommendUserRequest(user_id=users[0].user_id, top_k=6, model_type="transformer", mmr_lambda=0.7)
    )
    assert len(rec_data.items) == 6
    assert len(rec_data.history) > 0

    cold_data = endpoints["/api/cold-start"](
        ColdStartRequest(preferred_categories=["technology"], interest_query="", top_k=6, mmr_lambda=0.65)
    )
    assert len(cold_data.items) == 6

    search_data = endpoints["/api/search"](
        SearchRequest(query="quantum solar energy", top_k=5, model_type="baseline", search_scope="catalog")
    )
    assert len(search_data.items) > 0

    fuzzy_data = endpoints["/api/search"](
        SearchRequest(query="semiconduc", top_k=5, model_type="transformer", search_scope="catalog")
    )
    assert len(fuzzy_data.items) > 0


def test_live_rss_parser_and_live_search(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Open Source AI Agents Accelerate Software Testing - TechDaily</title>
        <link>https://example.com/ai-agents</link>
        <pubDate>Fri, 04 Dec 2026 08:00:00 GMT</pubDate>
        <description>&lt;p&gt;Developers adopt automated semantic test pipelines.&lt;/p&gt;</description>
        <source url="https://example.com">TechDaily</source>
      </item>
    </channel></rss>"""
    parsed = parse_google_news_rss(sample_xml, max_items=5)
    assert len(parsed) == 1
    assert parsed[0]["title"] == "Open Source AI Agents Accelerate Software Testing"
    assert parsed[0]["url"] == "https://example.com/ai-agents"

    import src.api.app as app_mod
    monkeypatch.setattr(app_mod, "fetch_live_news", lambda query, max_items=10: parsed)
    app = app_mod.create_app()
    endpoints = {getattr(r, "path", None): getattr(r, "endpoint", None) for r in app.routes}
    live_resp = endpoints["/api/search"](
        SearchRequest(query="AI agents testing", top_k=5, model_type="transformer", search_scope="live")
    )
    assert len(live_resp.items) == 1
    assert live_resp.items[0].url == "https://example.com/ai-agents"

    # Hybrid search on an out-of-catalog query must include live items instead of blocking them
    hybrid_resp = endpoints["/api/search"](
        SearchRequest(query="AI agents testing", top_k=5, model_type="transformer", search_scope="hybrid")
    )
    assert any(it.news_id.startswith("LIVE_") for it in hybrid_resp.items)

    # Bilingual Vietnamese topic search should surface matching catalog category articles
    vi_topic_resp = endpoints["/api/search"](
        SearchRequest(query="thể thao", top_k=5, model_type="transformer", search_scope="catalog")
    )
    assert len(vi_topic_resp.items) == 5
    assert all(it.category == "sports" for it in vi_topic_resp.items)

    # Cold-start interest_query works even when live_query_encoder is offline
    cold_q_resp = endpoints["/api/cold-start"](
        ColdStartRequest(preferred_categories=[], interest_query="solar quantum", top_k=4, mmr_lambda=0.7)
    )
    assert len(cold_q_resp.items) == 4

    # Article detail for cached live item (without external web fetch)
    live_detail = endpoints["/api/article/{news_id}"](live_resp.items[0].news_id, fetch_web=False)
    assert live_detail.article.title == "Open Source AI Agents Accelerate Software Testing"
    assert len(live_detail.paragraphs) >= 1

    # Article detail for catalog item + live history update
    users = endpoints["/api/users"]()
    target_uid = users[0].user_id
    initial_count = users[0].history_count
    cat_detail = endpoints["/api/article/{news_id}"]("S016", fetch_web=False)
    assert len(cat_detail.related_items) == 4
    updated_user = endpoints["/api/users/{user_id}/history"](
        target_uid, AddHistoryRequest(news_id="S016")
    )
    assert updated_user.history_count == initial_count + 1

    added = endpoints["/api/items"](
        AddArticleRequest(
            title="Solid State Battery Pilot Enters Production",
            abstract="Automakers test high-density solid electrolyte cells for electric vehicles.",
            category="technology",
        )
    )
    assert added.news_id.startswith("NEW_")


def test_benchmark_and_error_analysis_pipeline(tmp_path: Path) -> None:
    df, emb, users = load_sample_catalog_and_embeddings()
    all_ids = df["news_id"].tolist()
    splits = {
        "val_warm": [
            {"user_id": "u1", "history": users[0]["history"], "positives": [all_ids[10], all_ids[11]], "candidates": []},
        ],
        "test_warm": [
            {"user_id": "u1", "history": users[0]["history"], "positives": [all_ids[12]], "candidates": []},
            {"user_id": "u2", "history": users[1]["history"], "positives": [all_ids[8]], "candidates": []},
        ],
        "test_cold": [
            {"user_id": "c1", "history": [], "positives": [all_ids[0]], "candidates": []},
        ],
    }

    cfg = load_config()
    cfg["evaluation"]["reports_dir"] = str(tmp_path / "reports")
    cfg["evaluation"]["figures_dir"] = str(tmp_path / "reports" / "figures")
    cfg["evaluation"]["k_values"] = [5, 10]
    cfg["evaluation"]["primary_k"] = 10

    res = run_benchmark(df, emb, splits, cfg)
    assert (tmp_path / "reports" / "metrics_summary.json").exists()
    assert (tmp_path / "reports" / "comparison_table.md").exists()
    assert (tmp_path / "reports" / "figures" / "model_comparison_test.png").exists()

    main_key = f"Transformer + MMR (lambda={cfg['model']['mmr_lambda']})"
    ea = generate_error_analysis(
        catalog_df=df,
        test_records=splits["test_warm"],
        baseline_preds=res["test_predictions"]["TF-IDF Baseline"],
        main_preds=res["test_predictions"][main_key],
        output_path=tmp_path / "reports" / "error_analysis_samples.md",
        k=10,
    )
    assert ea["total_evaluated_users"] == 2
    assert (tmp_path / "reports" / "error_analysis_samples.md").exists()
