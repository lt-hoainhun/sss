"""Preprocess MIND-small into a clean catalog and chronological train/val/test splits."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pandas as pd


NEWS_COLUMNS = [
    "news_id",
    "category",
    "subcategory",
    "title",
    "abstract",
    "url",
    "title_entities",
    "abstract_entities",
]

BEHAVIOR_COLUMNS = [
    "impression_id",
    "user_id",
    "time",
    "history",
    "impressions",
]


def format_article_text(row: pd.Series) -> str:
    """Build a unified content string for embedding and TF-IDF models."""
    category = str(row.get("category", "")).strip()
    subcategory = str(row.get("subcategory", "")).strip().replace("_", " ")
    title = str(row.get("title", "")).strip()
    abstract = str(row.get("abstract", "")).strip()

    topic = f"{category} - {subcategory}".strip(" -")
    parts = []
    if topic:
        parts.append(f"[{topic}]")
    if title:
        parts.append(title)
    if abstract and abstract.lower() != "nan":
        parts.append(abstract)
    return " ".join(parts).strip()


def load_news_table(train_news_path: Path, dev_news_path: Path) -> pd.DataFrame:
    """Load and deduplicate news metadata from train and dev splits."""
    df_train = pd.read_csv(
        train_news_path,
        sep="\t",
        header=None,
        names=NEWS_COLUMNS,
        usecols=["news_id", "category", "subcategory", "title", "abstract", "url"],
        dtype=str,
        keep_default_na=False,
    )
    df_dev = pd.read_csv(
        dev_news_path,
        sep="\t",
        header=None,
        names=NEWS_COLUMNS,
        usecols=["news_id", "category", "subcategory", "title", "abstract", "url"],
        dtype=str,
        keep_default_na=False,
    )
    df = pd.concat([df_train, df_dev], ignore_index=True)
    df = df.drop_duplicates(subset=["news_id"], keep="first").reset_index(drop=True)
    df["title"] = df["title"].str.strip()
    df["abstract"] = df["abstract"].str.strip()
    df["category"] = df["category"].str.strip()
    df["subcategory"] = df["subcategory"].str.strip()
    df = df[df["title"] != ""].reset_index(drop=True)
    df["text"] = df.apply(format_article_text, axis=1)
    return df


def parse_behaviors(behaviors_path: Path) -> pd.DataFrame:
    """Parse MIND behaviors.tsv into structured history and positive/negative clicks."""
    df = pd.read_csv(
        behaviors_path,
        sep="\t",
        header=None,
        names=BEHAVIOR_COLUMNS,
        dtype=str,
        keep_default_na=False,
    )
    df["timestamp"] = pd.to_datetime(df["time"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return df


def _split_impressions(impressions_str: str) -> Tuple[List[str], List[str]]:
    """Extract clicked (label=1) and non-clicked (label=0) news IDs from impressions."""
    positives: List[str] = []
    negatives: List[str] = []
    for token in impressions_str.split():
        if "-" not in token:
            continue
        nid, label = token.rsplit("-", 1)
        if label == "1":
            positives.append(nid)
        elif label == "0":
            negatives.append(nid)
    return positives, negatives


def _dedupe_preserve_order(items: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def preprocess_mind_small(
    raw_dir: str | Path,
    processed_dir: str | Path,
    max_catalog_items: int = 15000,
    min_user_history: int = 3,
    val_ratio: float = 0.5,
    max_eval_users: int = 600,
    cold_start_eval_users: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Process MIND-small into catalog.parquet/csv and leakage-free train/val/test JSON splits."""
    raw_path = Path(raw_dir)
    out_path = Path(processed_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    news_df = load_news_table(
        raw_path / "train" / "news.tsv",
        raw_path / "dev" / "news.tsv",
    )
    valid_news_ids: Set[str] = set(news_df["news_id"].tolist())

    train_beh = parse_behaviors(raw_path / "train" / "behaviors.tsv")
    dev_beh = parse_behaviors(raw_path / "dev" / "behaviors.tsv")

    # 1. Build training popularity and training-period user click histories
    train_pop: Counter[str] = Counter()
    train_user_history: Dict[str, List[str]] = defaultdict(list)

    for row in train_beh.itertuples(index=False):
        hist_items = [nid for nid in row.history.split() if nid in valid_news_ids]
        pos_items, _ = _split_impressions(row.impressions)
        pos_items = [nid for nid in pos_items if nid in valid_news_ids]

        for nid in hist_items:
            train_pop[nid] += 1
        for nid in pos_items:
            train_pop[nid] += 1

        if row.user_id not in train_user_history and hist_items:
            train_user_history[row.user_id].extend(hist_items)
        train_user_history[row.user_id].extend(pos_items)

    # Deduplicate while preserving chronological order
    train_user_history = {
        uid: _dedupe_preserve_order(items)
        for uid, items in train_user_history.items()
    }

    # 2. Chronologically split dev behaviors into validation and test windows
    split_idx = int(len(dev_beh) * val_ratio)
    val_beh = dev_beh.iloc[:split_idx].copy()
    test_beh = dev_beh.iloc[split_idx:].copy()

    def build_eval_records(
        beh_df: pd.DataFrame,
        max_warm: int,
        max_cold: int,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Set[str]]:
        user_histories: Dict[str, List[str]] = {}
        user_positives: Dict[str, List[str]] = defaultdict(list)
        user_impressions: Dict[str, Set[str]] = defaultdict(set)

        for row in beh_df.itertuples(index=False):
            hist = [nid for nid in row.history.split() if nid in valid_news_ids]
            pos, neg = _split_impressions(row.impressions)
            pos = [nid for nid in pos if nid in valid_news_ids]
            neg = [nid for nid in neg if nid in valid_news_ids]
            if not pos:
                continue

            if row.user_id not in user_histories:
                user_histories[row.user_id] = hist
            user_positives[row.user_id].extend(pos)
            user_impressions[row.user_id].update(pos)
            user_impressions[row.user_id].update(neg)

        warm_records: List[Dict[str, Any]] = []
        cold_records: List[Dict[str, Any]] = []
        referenced_ids: Set[str] = set()

        for uid, pos_list in user_positives.items():
            # Combine train-period history with dev history, strictly excluding target items
            target_set = set(pos_list)
            prior_hist = train_user_history.get(uid, []) + user_histories.get(uid, [])
            clean_hist = [nid for nid in _dedupe_preserve_order(prior_hist) if nid not in target_set]
            clean_pos = _dedupe_preserve_order(pos_list)
            if not clean_pos:
                continue

            candidates = [nid for nid in user_impressions[uid] if nid not in set(clean_hist)]
            rec = {
                "user_id": uid,
                "history": clean_hist,
                "positives": clean_pos,
                "candidates": candidates,
            }
            if len(clean_hist) >= min_user_history:
                warm_records.append(rec)
            elif len(clean_hist) == 0:
                cold_records.append(rec)

        # Deterministic subsampling so evaluation runs quickly and reproducibly
        warm_records = sorted(warm_records, key=lambda r: (-len(r["positives"]), r["user_id"]))[:max_warm]
        cold_records = sorted(cold_records, key=lambda r: (-len(r["positives"]), r["user_id"]))[:max_cold]

        for rec in warm_records + cold_records:
            referenced_ids.update(rec["history"])
            referenced_ids.update(rec["positives"])
            referenced_ids.update(rec["candidates"])

        return warm_records, cold_records, referenced_ids

    val_warm, val_cold, val_refs = build_eval_records(val_beh, max_eval_users, cold_start_eval_users)
    test_warm, test_cold, test_refs = build_eval_records(test_beh, max_eval_users, cold_start_eval_users)

    # 3. Build a focused, representative catalog containing all evaluation items + top popular train items
    must_keep_ids = val_refs | test_refs
    # Ensure demo users' histories are also retained
    demo_users = val_warm[:20] + test_warm[:20]
    for rec in demo_users:
        must_keep_ids.update(rec["history"])

    remaining_slots = max(0, max_catalog_items - len(must_keep_ids))
    popular_ids = [
        nid for nid, _ in train_pop.most_common()
        if nid in valid_news_ids and nid not in must_keep_ids
    ][:remaining_slots]

    selected_ids = must_keep_ids | set(popular_ids)
    catalog_df = news_df[news_df["news_id"].isin(selected_ids)].copy()
    catalog_df["train_clicks"] = catalog_df["news_id"].map(lambda nid: int(train_pop.get(nid, 0)))
    catalog_df = catalog_df.sort_values(
        ["train_clicks", "news_id"], ascending=[False, True]
    ).reset_index(drop=True)

    catalog_set = set(catalog_df["news_id"].tolist())

    # Filter records against final catalog_set for strict consistency
    def filter_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        cleaned = []
        for rec in records:
            hist = [nid for nid in rec["history"] if nid in catalog_set]
            pos = [nid for nid in rec["positives"] if nid in catalog_set]
            cand = [nid for nid in rec["candidates"] if nid in catalog_set]
            if pos:
                cleaned.append({
                    "user_id": rec["user_id"],
                    "history": hist,
                    "positives": pos,
                    "candidates": cand,
                })
        return cleaned

    val_warm = filter_records(val_warm)
    val_cold = filter_records(val_cold)
    test_warm = filter_records(test_warm)
    test_cold = filter_records(test_cold)

    # 4. Save processed artifacts
    catalog_df.to_csv(out_path / "catalog.csv", index=False)

    # Save train user profiles for warm users appearing in train + eval
    train_profiles = {
        uid: [nid for nid in hist if nid in catalog_set]
        for uid, hist in list(train_user_history.items())[:5000]
        if any(nid in catalog_set for nid in hist)
    }

    with open(out_path / "train_profiles.json", "w", encoding="utf-8") as f:
        json.dump(train_profiles, f, indent=2)

    splits = {
        "val_warm": val_warm,
        "val_cold": val_cold,
        "test_warm": test_warm,
        "test_cold": test_cold,
    }
    with open(out_path / "splits.json", "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    # Save dataset summary stats for README / reporting
    stats = {
        "total_raw_news": int(len(news_df)),
        "catalog_items": int(len(catalog_df)),
        "num_categories": int(catalog_df["category"].nunique()),
        "top_categories": catalog_df["category"].value_counts().head(10).to_dict(),
        "train_behavior_rows": int(len(train_beh)),
        "val_behavior_rows": int(len(val_beh)),
        "test_behavior_rows": int(len(test_beh)),
        "val_warm_users": int(len(val_warm)),
        "val_cold_users": int(len(val_cold)),
        "test_warm_users": int(len(test_warm)),
        "test_cold_users": int(len(test_cold)),
        "avg_test_warm_history_len": round(
            sum(len(r["history"]) for r in test_warm) / max(1, len(test_warm)), 2
        ),
        "avg_test_warm_positives": round(
            sum(len(r["positives"]) for r in test_warm) / max(1, len(test_warm)), 2
        ),
    }
    with open(out_path / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("[preprocess] Dataset summary:")
    for k, v in stats.items():
        print(f"  - {k}: {v}")
    return stats
