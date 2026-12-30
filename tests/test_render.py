from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import pytest

from splitline.analysis import PROMPT_VERSION, extractive_analysis
from splitline.config import Settings
from splitline.models import Edition, Story
from splitline.render import render_site

NOW = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
NOW_ISO = "2026-12-30T12:00:00Z"
EDITION_ID = "2026-12-30-1730"
AI_SLUG = "tamil-nadu-quota-ruling-abc12345"
EXTRACTIVE_SLUG = "rupee-steady-rbi-00000000"

HINDU_TITLE = "Tamil Nadu moves Supreme Court against Madras HC verdict scrapping quota for Christian communities"
EXPRESS_TITLE = "Tamil Nadu moves SC against Madras HC order striking down quota for Christian converts"


def build_edition(make_article) -> Edition:
    hindu = make_article(
        "the-hindu",
        HINDU_TITLE,
        "The state appealed the order that struck down the quota for Christian converts.",
        url="https://www.thehindu.com/news/tamil-nadu-sc-quota/article1.ece",
        published_at="2026-12-30T11:00:00Z",
    )
    express = make_article(
        "indian-express",
        EXPRESS_TITLE,
        "The appeal argues the High Court misread the 1950 presidential order on conversion.",
        url="https://indianexpress.com/article/india/tamil-nadu-sc-quota/",
        published_at="2026-12-30T10:30:00Z",
    )
    mint = make_article(
        "mint",
        "Tamil Nadu moves top court on quota for Christian communities",
        "Syndicated copy of the report from agencies.",
        url="https://www.livemint.com/news/tamil-nadu-quota.html",
        published_at="2026-12-30T09:00:00Z",
        wire_copy=True,
    )
    ai_analysis = {
        "headline": "Tamil Nadu challenges quota ruling in Supreme Court",
        "split": "Reports focus on the legal challenge, one leading on the community and the other on the conversion clause.",
        "shared_facts": [
            {
                "fact": "Tamil Nadu has appealed a Madras High Court ruling on the quota.",
                "sources": ["the-hindu", "indian-express", "mint"],
            }
        ],
        "panels": [
            {
                "source_id": "the-hindu",
                "label": "Community focus",
                "gist": "The Hindu leads with the effect of the verdict on Christian communities.",
                "quote": "scrapping quota for Christian communities",
                "quote_from": "headline",
            },
            {
                "source_id": "indian-express",
                "label": "Legal framing",
                "gist": "Indian Express foregrounds the High Court order and Christian converts.",
                "quote": "order striking down quota for Christian converts",
                "quote_from": "headline",
            },
        ],
        "method": "llm",
        "model": "test/model",
        "prompt_version": PROMPT_VERSION,
        "generated_at": NOW_ISO,
    }
    ai_story = Story(slug=AI_SLUG, edition=EDITION_ID, analysis=ai_analysis, articles=[hindu, express, mint], created_at=NOW_ISO)

    rupee_hindu = make_article("the-hindu", "Rupee ends flat against dollar as RBI holds rates", "The rupee closed unchanged.", published_at="2026-12-30T09:30:00Z")
    rupee_mint = make_article("mint", "Rupee steady as RBI keeps repo rate unchanged", "Currency traders await the central bank's commentary.", published_at="2026-12-30T09:15:00Z")
    ex_story = Story(
        slug=EXTRACTIVE_SLUG,
        edition=EDITION_ID,
        analysis=extractive_analysis([rupee_hindu, rupee_mint], generated_at=NOW_ISO),
        articles=[rupee_hindu, rupee_mint],
        created_at=NOW_ISO,
    )
    return Edition(
        id=EDITION_ID,
        generated_at=NOW_ISO,
        generated_at_ist="2026-12-30T17:30+05:30",
        stories=[ai_story, ex_story],
        run={"ai_stories": 1, "sources_failed": [], "extractive_stories": 1},
    )


def read(settings: Settings, rel: str) -> str:
    return (settings.public_dir / rel).read_text(encoding="utf-8")


def all_html(settings: Settings) -> list[Path]:
    return sorted(settings.public_dir.rglob("*.html"))


def test_render_site_creates_pages_assets_and_machine_files(project, make_article, monkeypatch):
    monkeypatch.setenv("SITE_URL", "https://splitline.example")
    settings = Settings.load(root=project)
    edition = build_edition(make_article)

    written = render_site(settings, [edition], now=NOW)
    public = settings.public_dir

    expected = {
        "index.html",
        "404.html",
        "robots.txt",
        "sitemap.xml",
        "feed.xml",
        "archive/index.html",
        "about/index.html",
        f"editions/{EDITION_ID}/index.html",
        f"stories/{AI_SLUG}/index.html",
        f"stories/{EXTRACTIVE_SLUG}/index.html",
        "static/site.css",
        "static/favicon.svg",
    }
    actual = {path.relative_to(public).as_posix() for path in public.rglob("*") if path.is_file()}
    assert actual == expected
    assert {path.relative_to(public).as_posix() for path in written} == expected


def test_home_page_shows_lead_analysis_facts_and_more_stories(project, make_article):
    settings = Settings.load(root=project)
    render_site(settings, [build_edition(make_article)], now=NOW)
    html = read(settings, "index.html")

    assert "Tamil Nadu challenges quota ruling in Supreme Court" in html
    assert "AI framing analysis" in html
    assert "Community focus" in html and "Legal framing" in html
    assert "scrapping quota for Christian communities" in html
    assert "What they agree on" in html
    assert "Tamil Nadu has appealed a Madras High Court ruling on the quota." in html
    assert "More splits today" in html
    assert f'href="./stories/{EXTRACTIVE_SLUG}/"' in html
    assert "headlines only" in html


def test_ai_story_page_renders_panels_facts_coverage_and_disclosure(project, make_article):
    settings = Settings.load(root=project)
    render_site(settings, [build_edition(make_article)], now=NOW)
    html = read(settings, f"stories/{AI_SLUG}/index.html")

    assert "AI framing analysis" in html
    assert "Where they split" in html
    assert "Community focus" in html and "Legal framing" in html
    assert "The Hindu leads with the effect of the verdict on Christian communities." in html
    assert "Every report in this story" in html
    assert "Also covering this story" in html  # Mint carried wire copy only, so it is unpanelled
    assert "Syndicated" in html and "Wire copy" in html
    assert "How this comparison was made" in html and "test/model" in html
    assert "AI-written" in html or "language model" in html
    assert "More from this edition" in html
    # Publisher links open in a new tab without passing referrer or link equity.
    publisher_links = re.findall(r'<a [^>]*href="https://(?:www\.thehindu\.com|indianexpress\.com|www\.livemint\.com)[^"]*"[^>]*>', html)
    assert len(publisher_links) >= 4
    for tag in publisher_links:
        assert 'target="_blank"' in tag
        assert 'rel="noopener noreferrer nofollow"' in tag


def test_extractive_story_page_has_no_ai_claims(project, make_article):
    settings = Settings.load(root=project)
    render_site(settings, [build_edition(make_article)], now=NOW)
    html = read(settings, f"stories/{EXTRACTIVE_SLUG}/index.html")

    assert "Headlines only" in html
    assert "AI framing analysis" not in html
    assert "Where they split" not in html
    assert "What they agree on" not in html
    assert "No AI analysis is attached to this story yet." in html
    assert "Rupee ends flat against dollar as RBI holds rates" in html
    assert "Rupee steady as RBI keeps repo rate unchanged" in html


def test_every_page_is_static_html_with_resolving_internal_links(project, make_article, monkeypatch):
    monkeypatch.setenv("SITE_URL", "https://splitline.example")
    settings = Settings.load(root=project)
    render_site(settings, [build_edition(make_article)], now=NOW)
    public = settings.public_dir.resolve()
    html_files = all_html(settings)
    assert len(html_files) == 7

    for path in html_files:
        html = path.read_text(encoding="utf-8")
        assert "<script" not in html.lower(), path
        assert not re.search(r"\sstyle=", html, re.IGNORECASE), path
        assert not re.search(r"\son[a-z]+\s*=", html, re.IGNORECASE), path
        assert "javascript:" not in html.lower(), path

        for value in re.findall(r'(?:href|src)="([^"]+)"', html):
            if value.startswith(("https://", "http://", "mailto:", "#")):
                continue
            target = value.split("#", 1)[0].split("?", 1)[0]
            resolved = (path.parent / target).resolve()
            if resolved.is_dir() or value.endswith("/"):
                resolved = resolved / "index.html"
            assert resolved.is_file(), f"{path.name}: broken internal link {value!r}"
            assert public in resolved.parents, f"{path.name}: link escapes public/: {value!r}"

        for tag in re.findall(r"<a [^>]*target=\"_blank\"[^>]*>", html):
            assert 'rel="noopener noreferrer nofollow"' in tag, f"{path.name}: unsafe external link {tag}"


def test_absolute_urls_sitemap_and_feed_only_when_site_url_is_set(project, make_article, monkeypatch):
    monkeypatch.setenv("SITE_URL", "https://splitline.example")
    settings = Settings.load(root=project)
    render_site(settings, [build_edition(make_article)], now=NOW)

    home = read(settings, "index.html")
    assert '<link rel="canonical" href="https://splitline.example/">' in home
    assert 'href="https://splitline.example/feed.xml"' in home
    robots = read(settings, "robots.txt")
    assert "Sitemap: https://splitline.example/sitemap.xml" in robots

    ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    sitemap = ET.fromstring(read(settings, "sitemap.xml"))
    locs = {node.text for node in sitemap.findall("s:url/s:loc", ns)}
    assert locs == {
        "https://splitline.example/",
        "https://splitline.example/archive/",
        "https://splitline.example/about/",
        f"https://splitline.example/editions/{EDITION_ID}/",
        f"https://splitline.example/stories/{AI_SLUG}/",
        f"https://splitline.example/stories/{EXTRACTIVE_SLUG}/",
    }

    atom = {"a": "http://www.w3.org/2005/Atom"}
    feed = ET.fromstring(read(settings, "feed.xml"))
    entries = feed.findall("a:entry", atom)
    assert len(entries) == 2
    assert {entry.find("a:id", atom).text for entry in entries} == {
        f"https://splitline.example/stories/{AI_SLUG}/",
        f"https://splitline.example/stories/{EXTRACTIVE_SLUG}/",
    }
    assert feed.find("a:link[@rel='self']", atom).get("href") == "https://splitline.example/feed.xml"


def test_without_site_url_no_canonical_sitemap_or_feed(project, make_article):
    settings = Settings.load(root=project)
    render_site(settings, [build_edition(make_article)], now=NOW)

    assert not (settings.public_dir / "sitemap.xml").exists()
    assert not (settings.public_dir / "feed.xml").exists()
    assert (settings.public_dir / "robots.txt").is_file()
    assert "Sitemap:" not in read(settings, "robots.txt")
    assert 'rel="canonical"' not in read(settings, "index.html")
    assert '<link rel="alternate"' not in read(settings, "index.html")
    # Relative links still resolve without a configured domain.
    assert '<link rel="stylesheet" href="./static/site.css">' in read(settings, "index.html")
    assert '<link rel="stylesheet" href="../../static/site.css">' in read(settings, f"stories/{AI_SLUG}/index.html")


def test_render_escapes_feed_text_and_replaces_old_public_files(project, make_article):
    settings = Settings.load(root=project)
    settings.public_dir.mkdir(parents=True)
    (settings.public_dir / "stale.html").write_text("old build", encoding="utf-8")

    hostile = make_article(
        "the-hindu",
        '<script>alert("x")</script> Tamil Nadu quota verdict',
        "Excerpt with <img src=x onerror=alert(1)> markup.",
    )
    partner = make_article("indian-express", "Tamil Nadu quota verdict: what the High Court ruled", "The High Court struck down the quota.")
    story = Story(
        slug="hostile-story-00000000",
        edition=EDITION_ID,
        analysis=extractive_analysis([hostile, partner], generated_at=NOW_ISO),
        articles=[hostile, partner],
        created_at=NOW_ISO,
    )
    edition = Edition(id=EDITION_ID, generated_at=NOW_ISO, generated_at_ist="2026-12-30T17:30+05:30", stories=[story], run={})

    render_site(settings, [edition], now=NOW)

    assert not (settings.public_dir / "stale.html").exists()
    html = read(settings, "stories/hostile-story-00000000/index.html")
    assert "<script>alert" not in html
    assert "&lt;script&gt;alert" in html
    assert "<img src=x" not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html


def test_empty_archive_renders_helpful_empty_states(project):
    settings = Settings.load(root=project)
    render_site(settings, [], now=NOW)

    home = read(settings, "index.html")
    assert "No shared story on the wire right now." in home
    assert "Browse the archive" in home
    archive = read(settings, "archive/index.html")
    assert "The archive is empty." in archive
    assert {path.relative_to(settings.public_dir).as_posix() for path in all_html(settings)} == {
        "index.html",
        "404.html",
        "archive/index.html",
        "about/index.html",
    }
