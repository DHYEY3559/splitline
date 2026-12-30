from __future__ import annotations

from datetime import datetime, timezone

import httpx
import pytest

from splitline.config import SourceConfig
from splitline.feeds import fetch_all, fetch_source, parse_feed_bytes

SOURCE = SourceConfig(
    id="the-hindu",
    name="The Hindu",
    short="TH",
    tone=0,
    feed="https://www.thehindu.com/feed",
    homepage="https://www.thehindu.com/",
    category="National",
)

RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <title>The Hindu</title>
  <item>
    <title>Story one &amp; more</title>
    <link>https://www.thehindu.com/news/story-one?utm_source=rss</link>
    <pubDate>Wed, 30 Dec 2026 10:00:00 GMT</pubDate>
    <description><![CDATA[<p>First &amp; best <b>excerpt</b>.</p><script>x()</script>]]></description>
  </item>
  <item>
    <title>Undated entry</title>
    <link>https://www.thehindu.com/news/undated</link>
    <description>No date at all</description>
  </item>
  <item>
    <title>Story two</title>
    <link>https://www.thehindu.com/news/story-two</link>
    <pubDate>Wed, 30 Dec 2026 12:00:00 GMT</pubDate>
    <description>Second summary</description>
  </item>
  <item>
    <title>Story two</title>
    <link>https://www.thehindu.com/news/story-two</link>
    <pubDate>Wed, 30 Dec 2026 12:05:00 GMT</pubDate>
    <description>Duplicate entry</description>
  </item>
</channel></rss>"""


def test_parse_feed_bytes_extracts_clean_articles():
    now = datetime(2026, 12, 30, 13, 0, tzinfo=timezone.utc)
    articles = parse_feed_bytes(RSS.encode("utf-8"), SOURCE, now=now)

    assert [article.title for article in articles] == ["Story two", "Story one & more"]
    newest, oldest = articles
    assert newest.url == "https://www.thehindu.com/news/story-two"
    assert oldest.url == "https://www.thehindu.com/news/story-one"
    assert oldest.excerpt == "First & best excerpt."
    assert oldest.source_id == "the-hindu"
    assert oldest.published_at == "2026-12-30T10:00:00Z"


def test_parse_feed_bytes_skips_undated_entries():
    articles = parse_feed_bytes(RSS.encode("utf-8"), SOURCE)
    assert all(article.title != "Undated entry" for article in articles)


def test_parse_feed_bytes_rejects_html_page():
    with pytest.raises(ValueError, match="HTML page"):
        parse_feed_bytes(b"<!DOCTYPE html><html><body>Challenge</body></html>", SOURCE)


def test_parse_feed_bytes_rejects_empty_feed():
    with pytest.raises(ValueError, match="No entries"):
        parse_feed_bytes(b"<?xml version='1.0'?><rss version='2.0'><channel></channel></rss>", SOURCE)


def test_fetch_source_reports_http_errors_without_raising():
    transport = httpx.MockTransport(lambda request: httpx.Response(503, text="unavailable"))
    with httpx.Client(transport=transport) as client:
        result = fetch_source(SOURCE, client)
    assert result.ok is False
    assert result.error == "HTTP 503"
    assert result.articles == []


def test_fetch_source_parses_successful_response():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=RSS.encode("utf-8"), headers={"content-type": "application/rss+xml"})
    )
    with httpx.Client(transport=transport) as client:
        result = fetch_source(SOURCE, client)
    assert result.ok is True
    assert len(result.articles) == 2


def test_fetch_all_isolates_one_failed_feed(monkeypatch: pytest.MonkeyPatch):
    other = SourceConfig(
        id="mint",
        name="Mint",
        short="ML",
        tone=2,
        feed="https://www.livemint.com/feed",
        homepage="https://www.livemint.com/",
        category="Business",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if "livemint" in str(request.url):
            return httpx.Response(500, text="boom")
        return httpx.Response(200, content=RSS.encode("utf-8"))

    real_client = httpx.Client

    def fake_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr("splitline.feeds.httpx.Client", fake_client)
    results = fetch_all([SOURCE, other], user_agent="SplitlineTest/0.1")

    assert [result.source.id for result in results] == ["the-hindu", "mint"]
    assert results[0].ok is True and len(results[0].articles) == 2
    assert results[1].ok is False and results[1].error == "HTTP 500"
