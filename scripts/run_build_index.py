"""Step 2: Encode catalog items with Hugging Face Transformer sentence embeddings."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.models.embedding_encoder import SentenceEmbeddingEncoder


def main() -> None:
    cfg = load_config()
    processed_dir = Path(cfg["data"]["processed_dir"])
    catalog_path = processed_dir / "catalog.csv"
    if not catalog_path.exists():
        raise FileNotFoundError(
            f"Missing {catalog_path}. Run `python scripts/run_prepare_data.py` first."
        )

    catalog_df = pd.read_csv(catalog_path, dtype=str, keep_default_na=False)
    model_cfg = cfg["model"]

    encoder = SentenceEmbeddingEncoder(
        model_name=model_cfg["hf_model_name"],
        max_length=int(model_cfg["max_length"]),
    )
    embeddings = encoder.encode_texts(
        catalog_df["text"].tolist(),
        batch_size=int(model_cfg["batch_size"]),
        show_progress=True,
    )
    emb_path, ids_path = encoder.save_embeddings(
        embeddings=embeddings,
        news_ids=catalog_df["news_id"].tolist(),
        output_dir=processed_dir,
    )
    print(f"[build_index] Saved embeddings {embeddings.shape} -> {emb_path}")
    print(f"[build_index] Saved ID index -> {ids_path}")


if __name__ == "__main__":
    main()
