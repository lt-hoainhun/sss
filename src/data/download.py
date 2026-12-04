"""Download and extract the public MIND-small dataset."""

from pathlib import Path
import zipfile
from typing import Dict

import requests
from tqdm import tqdm


def download_file(url: str, dest_path: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Download a file from URL with streaming progress bar if not already present."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(f"[download] Using existing archive: {dest_path}")
        return dest_path

    print(f"[download] Fetching {url} -> {dest_path}")
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    total_size = int(response.headers.get("content-length", 0))

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    with open(tmp_path, "wb") as f, tqdm(
        total=total_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=dest_path.name,
    ) as pbar:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))

    tmp_path.replace(dest_path)
    return dest_path


def extract_zip(zip_path: Path, extract_dir: Path) -> Path:
    """Extract a ZIP archive into extract_dir if expected files are not yet extracted."""
    news_file = extract_dir / "news.tsv"
    behaviors_file = extract_dir / "behaviors.tsv"
    if news_file.exists() and behaviors_file.exists():
        print(f"[download] Already extracted: {extract_dir}")
        return extract_dir

    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] Extracting {zip_path} -> {extract_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    return extract_dir


def download_mind_small(raw_dir: str | Path, train_url: str, dev_url: str) -> Dict[str, Path]:
    """Download and extract MINDsmall_train and MINDsmall_dev archives."""
    raw_path = Path(raw_dir)
    train_zip = download_file(train_url, raw_path / "MINDsmall_train.zip")
    dev_zip = download_file(dev_url, raw_path / "MINDsmall_dev.zip")

    train_dir = extract_zip(train_zip, raw_path / "train")
    dev_dir = extract_zip(dev_zip, raw_path / "dev")
    return {"train": train_dir, "dev": dev_dir}
