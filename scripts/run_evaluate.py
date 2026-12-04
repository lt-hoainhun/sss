"""Step 3: Evaluate Baseline vs Transformer Main Model and generate reports/charts."""

import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.evaluation.error_analysis import generate_error_analysis
from src.evaluation.evaluator import run_benchmark
from src.models.embedding_encoder import SentenceEmbeddingEncoder


def main() -> None:
    cfg = load_config()
    processed_dir = Path(cfg["data"]["processed_dir"])
    reports_dir = Path(cfg["evaluation"]["reports_dir"])

    catalog_df = pd.read_csv(processed_dir / "catalog.csv", dtype=str, keep_default_na=False)
    catalog_df["train_clicks"] = pd.to_numeric(catalog_df["train_clicks"], errors="coerce").fillna(0).astype(int)

    embeddings, emb_ids = SentenceEmbeddingEncoder.load_embeddings(processed_dir)
    if emb_ids != catalog_df["news_id"].tolist():
        raise ValueError("Catalog IDs and cached embedding IDs are misaligned. Rebuild index.")

    with open(processed_dir / "splits.json", "r", encoding="utf-8") as f:
        splits = json.load(f)

    result = run_benchmark(
        catalog_df=catalog_df,
        item_embeddings=embeddings,
        splits=splits,
        cfg=cfg,
    )

    test_warm = splits.get("test_warm", [])
    preds = result["test_predictions"]
    main_key = f"Transformer + MMR (lambda={cfg['model']['mmr_lambda']})"
    if test_warm and "TF-IDF Baseline" in preds and main_key in preds:
        generate_error_analysis(
            catalog_df=catalog_df,
            test_records=test_warm,
            baseline_preds=preds["TF-IDF Baseline"],
            main_preds=preds[main_key],
            output_path=reports_dir / "error_analysis_samples.md",
            k=int(cfg["evaluation"]["primary_k"]),
        )

    print("[evaluate] Done! Comparison table saved to:", reports_dir / "comparison_table.md")


if __name__ == "__main__":
    main()
