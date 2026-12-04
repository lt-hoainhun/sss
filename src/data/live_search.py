"""Tìm kiếm tin tức trực tuyến tiếng Việt qua Google News RSS và Bing News RSS."""

import hashlib
import html
import re
from typing import Any, Dict, List
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET

import requests


_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def _clean_html(raw_text: str) -> str:
    """Loại bỏ thẻ HTML và chuẩn hóa khoảng trắng từ mô tả RSS."""
    unescaped = html.unescape(raw_text or "")
    stripped = _TAG_RE.sub(" ", unescaped)
    return _WS_RE.sub(" ", stripped).strip()


def parse_news_rss(xml_content: str, max_items: int = 12, default_category: str = "thế giới") -> List[Dict[str, Any]]:
    """Phân tích XML RSS từ Google News, VnExpress hoặc Bing News thành danh sách bài báo chuẩn."""
    if not xml_content or not xml_content.strip():
        return []

    root = ET.fromstring(xml_content)
    items: List[Dict[str, Any]] = []

    for node in root.findall(".//item")[:max_items]:
        raw_title = (node.findtext("title") or "").strip()
        link = (node.findtext("link") or "").strip()
        raw_desc = (node.findtext("description") or "").strip()
        source = (node.findtext("source") or "").strip()
        pub_date = (node.findtext("pubDate") or "").strip()

        title = raw_title
        if " - " in raw_title:
            parts = raw_title.rsplit(" - ", 1)
            if len(parts[0]) > 12:
                title = parts[0].strip()
                if not source:
                    source = parts[1].strip()
        source = source or "Tin trực tuyến"

        abstract = _clean_html(raw_desc)
        if not abstract or abstract == title:
            abstract = f"Nguồn: {source}" + (f" ({pub_date})" if pub_date else ".")

        if not title:
            continue

        digest = hashlib.md5(f"{title}|{link}".encode("utf-8")).hexdigest()[:8].upper()
        items.append(
            {
                "news_id": f"LIVE_{digest}",
                "category": default_category,
                "subcategory": source.lower()[:32],
                "title": title,
                "abstract": abstract,
                "url": link,
                "train_clicks": 0,
                "source_label": source,
            }
        )
    return items


parse_google_news_rss = parse_news_rss


def fetch_live_news(query: str, max_items: int = 12, timeout: int = 8) -> List[Dict[str, Any]]:
    """Tìm kiếm tin tức tiếng Việt trực tuyến theo từ khóa từ Google News RSS / Bing News RSS."""
    clean_query = query.strip()
    if not clean_query:
        return []

    encoded_q = quote_plus(clean_query)
    google_vi_url = f"https://news.google.com/rss/search?q={encoded_q}&hl=vi&gl=VN&ceid=VN:vi"
    bing_vi_url = f"https://www.bing.com/news/search?q={encoded_q}&setlang=vi&format=rss"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; SemanticNewsRec/1.0)"}

    last_exc: Exception | None = None
    for rss_url in (google_vi_url, bing_vi_url):
        try:
            resp = requests.get(rss_url, timeout=timeout, headers=headers)
            resp.raise_for_status()
            items = parse_news_rss(resp.text, max_items=max_items)
            if items:
                return items
        except Exception as exc:
            last_exc = exc

    if last_exc is not None:
        raise last_exc
    return []
