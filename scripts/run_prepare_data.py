"""Bước 1: Chuẩn bị dữ liệu tiếng Việt (mặc định) hoặc tải MIND-small."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.data.download import download_mind_small
from src.data.preprocess import preprocess_mind_small
from src.data.vietnamese_dataset import build_vietnamese_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Chuẩn bị dữ liệu cho SemanticNewsRec")
    parser.add_argument(
        "--dataset",
        choices=["vietnamese-news", "mind-small"],
        default=None,
        help="Chọn bộ dữ liệu (mặc định đọc từ configs/config.yaml)",
    )
    parser.add_argument(
        "--no-rss",
        action="store_true",
        help="Không thu thập RSS trực tuyến, chỉ dùng tập bài viết tiếng Việt có sẵn",
    )
    args = parser.parse_args()

    cfg = load_config()
    data_cfg = cfg["data"]
    dataset_choice = args.dataset or data_cfg.get("dataset", "vietnamese-news")

    if dataset_choice == "mind-small":
        download_mind_small(
            raw_dir=data_cfg["raw_dir"],
            train_url=data_cfg["train_url"],
            dev_url=data_cfg["dev_url"],
        )
        preprocess_mind_small(
            raw_dir=data_cfg["raw_dir"],
            processed_dir=data_cfg["processed_dir"],
            max_catalog_items=data_cfg["max_catalog_items"],
            min_user_history=data_cfg["min_user_history"],
            val_ratio=data_cfg["val_ratio"],
            max_eval_users=data_cfg["max_eval_users"],
            cold_start_eval_users=data_cfg["cold_start_eval_users"],
            seed=cfg["project"]["seed"],
        )
    else:
        build_vietnamese_dataset(
            processed_dir=data_cfg["processed_dir"],
            min_user_history=data_cfg["min_user_history"],
            val_ratio=data_cfg["val_ratio"],
            max_eval_users=data_cfg["max_eval_users"],
            cold_start_eval_users=data_cfg["cold_start_eval_users"],
            seed=cfg["project"]["seed"],
            fetch_rss=not args.no_rss,
        )


if __name__ == "__main__":
    main()
