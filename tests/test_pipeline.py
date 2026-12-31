from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from splitline.config import Settings
from splitline.feeds import FetchResult
from splitline.models import Edition
from splitline.pipeline import PipelineError, load_editions, refresh, story_cap_for

NOW = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
SILENT = lambda _message: None  # noqa: E731

TAMIL_1 = "Tamil Nadu moves Supreme Court against Madras HC verdict scrapping quota for Christian communities"
TAMIL_2 = "Tamil Nadu moves SC against Madras HC order striking down quota for Christian converts"
RUPEE_1 = "Rupee steady against dollar as RBI keeps repo rates unchanged"
RUPEE_2 = "Rupee holds steady against dollar as RBI keeps key rates unchanged"


def fetch_result(source, *articles) -> FetchResult:
    return FetchResult(source=source, articles=list(articles), ok=True)


def edition_files(settings: Settings) -> list[str]:
    return sorted(path.name for path in settings.editions_dir.glob("*.json"))


def test_refresh_saves_edition_and_renders(settings, make_article, monkeypatch):
    articles = {
        "the-hindu": make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota."),
        "indian-express": make_article("indian-express", TAMIL_2, "The appeal argues the High Court misread the 1950 order."),
        "mint": make_article("mint", RUPEE_1, "The rupee ended flat after the central bank kept rates unchanged."),
    }
    results = [fetch_result(source, articles[source.id]) for source in settings.sources]
    monkeypatch.setattr("splitline.pipeline.fetch_all", lambda *args, **kwargs: results)

    result = refresh(settings, now=NOW, render=True, log=SILENT)

    assert result.deterministic == 1
    assert result.cached == 0
    assert result.edition.id == "2026-12-30-1730"  # 12:00 UTC = 17:30 IST
    assert result.edition_path.is_file()
    assert edition_files(settings) == ["2026-12-30-1730.json"]

    edition = load_editions(settings.editions_dir)[0]
    assert len(edition.stories) == 1
    story = edition.stories[0]
    assert story.method == "deterministic"
    assert story.source_count == 2
    assert edition.run["sources_ok"] == 3
    assert edition.run["articles_fetched"] == 3 and edition.run["articles_fresh"] == 3
    assert edition.run["deterministic_stories"] == 1
    assert edition.run["cached_stories"] == 0
    assert edition.run["theme_slot"] == "evening"  # NOW 12:00 UTC = 17:30 IST
    assert edition.run["stories_cap"] == 20  # evening is the big edition
    assert edition.run["theme_angle"] in {"legal", "economic", "political", "policy", "community", "human", "general"}

    assert (settings.root / "public" / "index.html").is_file()
    story_html = (settings.root / "public" / "stories" / story.slug / "index.html").read_text(encoding="utf-8")
    assert "Every report in this story" in story_html
    assert TAMIL_1 in story_html


def test_refresh_second_run_serves_from_cache(project, make_article, monkeypatch):
    settings = Settings.load(root=project)
    articles = [
        make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota."),
        make_article("indian-express", TAMIL_2, "The appeal argues the High Court misread the 1950 order."),
    ]
    results = [fetch_result(settings.sources[0], articles[0]), fetch_result(settings.sources[1], articles[1])]
    monkeypatch.setattr("splitline.pipeline.fetch_all", lambda *args, **kwargs: results)

    first = refresh(settings, now=NOW, render=True, log=SILENT)
    assert first.deterministic == 1 and first.cached == 0

    later = NOW + timedelta(hours=1)
    second = refresh(settings, now=later, render=True, log=SILENT)
    assert second.deterministic == 0 and second.cached == 1
    assert second.edition.id == "2026-12-30-1830"
    assert second.edition.stories[0].slug == first.edition.stories[0].slug
    assert second.edition.run["cached_stories"] == 1
    assert edition_files(settings) == ["2026-12-30-1730.json", "2026-12-30-1830.json"]


def test_refresh_prunes_old_editions(settings, make_article, monkeypatch):
    settings.editions_dir.mkdir(parents=True)
    old = Edition(
        id="2026-12-01-0830",
        generated_at="2026-12-01T03:00:00Z",
        generated_at_ist="2026-12-01T08:30+05:30",
        stories=[],
        run={},
    )
    (settings.editions_dir / "2026-12-01-0830.json").write_text(json.dumps(old.to_dict()), encoding="utf-8")
    monkeypatch.setattr(
        "splitline.pipeline.fetch_all",
        lambda *args, **kwargs: [
            fetch_result(settings.sources[0], make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota.")),
            fetch_result(settings.sources[1], make_article("indian-express", TAMIL_2, "The appeal argues the High Court misread the 1950 order.")),
        ],
    )

    refresh(settings, now=NOW, render=False, log=SILENT)

    assert edition_files(settings) == ["2026-12-30-1730.json"]


def test_refresh_raises_when_every_feed_fails(settings, monkeypatch):
    failed = [FetchResult(source=source, ok=False, error="HTTP 503") for source in settings.sources]
    monkeypatch.setattr("splitline.pipeline.fetch_all", lambda *args, **kwargs: failed)

    with pytest.raises(PipelineError):
        refresh(settings, now=NOW, render=False, log=SILENT)

    assert edition_files(settings) == []


def test_refresh_drops_stale_articles(settings, make_article, monkeypatch):
    stale = make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota.", published_at="2026-12-20T10:00:00Z")
    fresh = make_article("indian-express", TAMIL_2, "The appeal argues the High Court misread the 1950 order.")
    monkeypatch.setattr(
        "splitline.pipeline.fetch_all",
        lambda *args, **kwargs: [fetch_result(settings.sources[0], stale), fetch_result(settings.sources[1], fresh)],
    )

    result = refresh(settings, now=NOW, render=False, log=SILENT)

    assert result.edition.run["articles_fetched"] == 2
    assert result.edition.run["articles_fresh"] == 1
    assert result.edition.stories == []


def test_story_cap_for_big_evening_editions():
    assert story_cap_for("evening", 12) == 20
    assert story_cap_for("evening", 5) == 20
    assert story_cap_for("morning", 12) == 12
    assert story_cap_for("night", 12) == 12
