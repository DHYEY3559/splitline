from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import pytest

from splitline.analysis import ANALYSIS_VERSION, deterministic_analysis, extractive_analysis
from splitline.config import Settings
from splitline.models import Edition, Story
from splitline.render import render_site

NOW = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
NOW_ISO = "2026-12-30T12:00:00Z"
EDITION_ID = "2026-12-30-1730"
DETERMINISTIC_SLUG = "tamil-nadu-quota-ruling-abc12345"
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
    det_analysis = deterministic_analysis([hindu, express, mint], generated_at=NOW_ISO)
    det_story = Story(
        slug=DETERMINISTIC_SLUG,
        edition=EDITION_ID,
        analysis=det_analysis,
        articles=[hindu, express, mint],
        created_at=NOW_ISO,
    )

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
        stories=[det_story, ex_story],
        run={"deterministic_stories": 1, "sources_failed": [], "cached_stories": 0},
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
        f"stories/{DETERMINISTIC_SLUG}/index.html",
        f"stories/{EXTRACTIVE_SLUG}/index.html",
        "static/site.css",
        "static/favicon.svg",
    }
    actual = {path.relative_to(public).as_posix() for path in public.rglob("*") if path.is_file()}
    assert actual == expected
    assert {path.relative_to(public).as_posix() for path in written} == expected


def test_home_page_teases_lead_then_lists_more_splits(project, make_article):
    settings = Settings.load(root=project)
    render_site(settings, [build_edition(make_article)], now=NOW)
    html = read(settings, "index.html")

    # Edition generated 12:00 UTC = 17:30 IST, no stored theme -> evening/general fallback.
    assert '<body class="slot-evening angle-general">' in html
    assert "Tamil Nadu Moves" in html
    # The lead comparison lives only on its story page — not duplicated here.
    assert "Where they split" not in html
    assert "What they agree on" not in html
    assert "scrapping quota for Christian communities" not in html
    assert "Tamil Nadu" in html and "The Hindu" in html and "Indian Express" in html
    # "More splits today" sits immediately after the lead story block.
    assert "More splits today" in html
    assert html.index("More splits today") > html.index("See how")
    assert f'href="./stories/{EXTRACTIVE_SLUG}/"' in html
    assert "headlines only" in html


def test_deterministic_story_page_renders_panels_facts_coverage(project, make_article):
    settings = Settings.load(root=project)
    render_site(settings, [build_edition(make_article)], now=NOW)
    html = read(settings, f"stories/{DETERMINISTIC_SLUG}/index.html")

    assert "Where they split" in html
    assert "Community" in html and "Legal" in html
    assert "scrapping quota for Christian communities" in html
    assert "Every report in this story" in html
    assert "Also covering this story" in html  # Mint carried wire copy only, so it is unpanelled
    assert "Syndicated" in html and "Wire copy" in html
    assert "How this comparison was made" in html
    assert "More from this edition" in html
    # Publisher links open in a new tab without passing referrer or link equity.
    publisher_links = re.findall(r'<a [^>]*href="https://(?:www\.thehindu\.com|indianexpress\.com|www\.livemint\.com)[^\"]*"[^>]*>', html)
    assert len(publisher_links) >= 4
    for tag in publisher_links:
        assert 'target="_blank"' in tag
        assert 'rel="noopener noreferrer nofollow"' in tag


def test_extractive_story_page_has_no_analysis_claims(project, make_article):
    settings = Settings.load(root=project)
    render_site(settings, [build_edition(make_article)], now=NOW)
    html = read(settings, f"stories/{EXTRACTIVE_SLUG}/index.html")

    assert "Headlines only" in html
    assert "Where they split" not in html
    assert "What they agree on" not in html
    assert "No analysis is attached to this story yet." in html
    assert "Rupee ends flat against dollar as RBI holds rates" in html
    assert "Rupee steady as RBI keeps repo rate unchanged" in html


def test_edition_theme_renders_on_pages_and_archive_dot(project, make_article):
    settings = Settings.load(root=project)
    edition = build_edition(make_article)
    edition.run["theme_slot"] = "morning"
    edition.run["theme_angle"] = "legal"
    render_site(settings, [edition], now=NOW)

    home = read(settings, "index.html")
    assert '<body class="slot-morning angle-legal">' in home

    edition_html = read(settings, f"editions/{EDITION_ID}/index.html")
    assert '<body class="slot-morning angle-legal">' in edition_html
    assert "Morning legal edition" in edition_html
    assert "Edition · Morning · Legal theme" in edition_html

    story_html = read(settings, f"stories/{DETERMINISTIC_SLUG}/index.html")
    assert '<body class="slot-morning angle-legal">' in story_html

    archive_html = read(settings, "archive/index.html")
    assert "edition-row__theme dot--legal" in archive_html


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
        f"https://splitline.example/stories/{DETERMINISTIC_SLUG}/",
        f"https://splitline.example/stories/{EXTRACTIVE_SLUG}/",
    }

    atom = {"a": "http://www.w3.org/2005/Atom"}
    feed = ET.fromstring(read(settings, "feed.xml"))
    entries = feed.findall("a:entry", atom)
    assert len(entries) == 2
    assert {entry.find("a:id", atom).text for entry in entries} == {
        f"https://splitline.example/stories/{DETERMINISTIC_SLUG}/",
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
    assert '<link rel="stylesheet" href="../../static/site.css">' in read(settings, f"stories/{DETERMINISTIC_SLUG}/index.html")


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
