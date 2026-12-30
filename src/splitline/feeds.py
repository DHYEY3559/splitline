"""RSS/Atom ingestion. Feeds only — no article-page scraping, no paywall bypass."""

from __future__ import annotations

import calendar
import concurrent.futures
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable

import feedparser
import httpx

from .config import SourceConfig
from .models import Article
from .textutil import canonical_url, normalize_title, strip_html, truncate

MAX_ENTRIES_PER_FEED = 30
MAX_TITLE_CHARS = 220
MAX_EXCERPT_CHARS = 600
FETCH_TIMEOUT_SECONDS = 20.0

_DATE_HINTS = re.compile(r"^\s*(<!doctype\s+html|<html[\s>])", re.IGNORECASE)


@dataclass
class FetchResult:
    source: SourceConfig
    articles: list[Article] = field(default_factory=list)
    ok: bool = False
    error: str = ""

    def status_dict(self) -> dict:
        return {
            "id": self.source.id,
            "name": self.source.name,
            "ok": self.ok,
            "count": len(self.articles),
            "error": self.error,
        }


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _entry_datetime(entry: dict, fallback: datetime) -> str:
    for key in ("published_parsed", "updated_parsed", "created_parsed"):
        parsed = entry.get(key)
        if parsed:
            try:
                return _iso_utc(datetime(*parsed[:6], tzinfo=timezone.utc))
            except (TypeError, ValueError):
                pass
    return _iso_utc(fallback)


def _short_error(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    if isinstance(exc, httpx.RequestError):
        return f"network error ({type(exc).__name__})"
    return f"{type(exc).__name__}: {exc}"[:180]


def parse_feed_bytes(content: bytes, source: SourceConfig, now: datetime | None = None) -> list[Article]:
    """Parse a feed body into clean Article records. Raises ValueError for non-feeds."""
    now = now or datetime.now(timezone.utc)
    head = content[:600].lstrip()
    if _DATE_HINTS.match(head.decode("utf-8", "ignore")):
        raise ValueError("Feed returned an HTML page, not RSS/Atom")
    parsed = feedparser.parse(content)
    if not parsed.entries:
        raise ValueError("No entries found in feed")

    articles: list[Article] = []
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    for entry in parsed.entries[: MAX_ENTRIES_PER_FEED * 2]:
        title = truncate(strip_html(entry.get("title")), MAX_TITLE_CHARS)
        url = canonical_url(entry.get("link"))
        if not title or not url:
            continue
        # Undated entries are skipped: otherwise an old story can resurface as "new".
        if not any(entry.get(k) for k in ("published_parsed", "updated_parsed", "created_parsed")):
            continue
        summary = entry.get("summary") or entry.get("description") or ""
        if not summary and entry.get("content"):
            summary = entry["content"][0].get("value", "")
        excerpt = truncate(strip_html(summary), MAX_EXCERPT_CHARS)
        normalized_title = normalize_title(title)
        if url in seen_urls or normalized_title in seen_titles:
            continue
        seen_urls.add(url)
        seen_titles.add(normalized_title)
        articles.append(
            Article(
                source_id=source.id,
                source_name=source.name,
                title=title,
                url=url,
                excerpt=excerpt,
                published_at=_entry_datetime(entry, now),
                category=source.category,
                language=source.language,
                tone=source.tone % 6,
            )
        )
    if not articles:
        raise ValueError("Feed had no usable, dated entries")
    articles.sort(key=lambda article: article.published_at, reverse=True)
    return articles[:MAX_ENTRIES_PER_FEED]


def fetch_source(source: SourceConfig, client: httpx.Client, now: datetime | None = None) -> FetchResult:
    try:
        response = client.get(source.feed)
        response.raise_for_status()
        articles = parse_feed_bytes(response.content, source, now=now)
        return FetchResult(source=source, articles=articles, ok=True)
    except Exception as exc:  # noqa: BLE001 - one broken feed must never stop the edition
        return FetchResult(source=source, ok=False, error=_short_error(exc))


def fetch_all(
    sources: Iterable[SourceConfig],
    user_agent: str,
    timeout: float = FETCH_TIMEOUT_SECONDS,
    max_workers: int = 6,
    now: datetime | None = None,
) -> list[FetchResult]:
    """Fetch every feed with a small, polite thread pool. Order matches the registry."""
    source_list = list(sources)
    if not source_list:
        return []
    now = now or datetime.now(timezone.utc)
    headers = {
        "User-Agent": user_agent,
        "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml;q=0.9, */*;q=0.5",
    }
    results: dict[str, FetchResult] = {}
    with httpx.Client(headers=headers, follow_redirects=True, timeout=timeout) as client:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_to_source = {
                pool.submit(fetch_source, source, client, now): source for source in source_list
            }
            for future in concurrent.futures.as_completed(future_to_source):
                source = future_to_source[future]
                try:
                    results[source.id] = future.result()
                except Exception as exc:  # noqa: BLE001 - defensive; fetch_source normally catches
                    results[source.id] = FetchResult(source=source, ok=False, error=_short_error(exc))
    return [results[source.id] for source in source_list]
