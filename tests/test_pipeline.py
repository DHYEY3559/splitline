from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from splitline.config import Settings
from splitline.feeds import FetchResult
from splitline.llm import LLMResponse
from splitline.models import Edition
from splitline.pipeline import PipelineError, load_editions, refresh

NOW = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
SILENT = lambda _message: None  # noqa: E731

TAMIL_1 = "Tamil Nadu moves Supreme Court against Madras HC verdict scrapping quota for Christian communities"
TAMIL_2 = "Tamil Nadu moves SC against Madras HC order striking down quota for Christian converts"
RUPEE_1 = "Rupee steady against dollar as RBI keeps repo rates unchanged"
RUPEE_2 = "Rupee holds steady against dollar as RBI keeps key rates unchanged"


def make_auto_llm(instances: list):
    """A stand-in LLMClient that returns a schema-valid, quote-grounded reply for any prompt."""

    class AutoLLM:
        def __init__(self, config):
            self.config = config
            self.calls = 0
            instances.append(self)

        def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
            self.calls += 1
            outlets = json.loads(user_prompt)["outlets"]
            framing = [outlet for outlet in outlets if outlet["framing"]]
            chosen = (framing if len(framing) >= 2 else outlets)[:4]
            ids = [outlet["source_id"] for outlet in outlets]
            reply = {
                "headline": f"Test desk summary of the report from {chosen[0]['source_id']}",
                "split": "The outlets emphasise different aspects of the same event in their latest reports.",
                "shared_facts": [
                    {
                        "fact": "Both outlets report the same event in their latest coverage of the day.",
                        "sources": ids[:2],
                    }
                ],
                "panels": [
                    {
                        "source_id": outlet["source_id"],
                        "label": "Test framing",
                        "gist": "This outlet foregrounds the event in its own distinct style compared with the others.",
                        "quote": outlet["title"],
                    }
                    for outlet in chosen
                ],
            }
            return LLMResponse(content=json.dumps(reply), model=self.config.model, usage={"total_tokens": 10}, attempts=1)

    return AutoLLM


def fetch_result(source, *articles) -> FetchResult:
    return FetchResult(source=source, articles=list(articles), ok=True)


def patch_feeds(monkeypatch: pytest.MonkeyPatch, results: list[FetchResult]) -> None:
    monkeypatch.setattr("splitline.pipeline.fetch_all", lambda *args, **kwargs: results)


def edition_files(settings: Settings) -> list[str]:
    return sorted(path.name for path in settings.editions_dir.glob("*.json"))


def test_refresh_without_llm_saves_edition_and_renders(settings, make_article, monkeypatch):
    articles = {
        "the-hindu": make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota."),
        "indian-express": make_article("indian-express", TAMIL_2, "The appeal argues the High Court misread the 1950 order."),
        "mint": make_article("mint", RUPEE_1, "The rupee ended flat after the central bank kept rates unchanged."),
    }
    results = [fetch_result(source, articles[source.id]) for source in settings.sources]
    patch_feeds(monkeypatch, results)

    result = refresh(settings, now=NOW, use_llm=False, render=True, log=SILENT)

    assert result.llm_enabled is False
    assert result.llm_calls == 0 and result.extractive == 1
    assert result.edition.id == "2026-12-30-1730"  # 12:00 UTC = 17:30 IST
    assert result.edition_path.is_file()
    assert edition_files(settings) == ["2026-12-30-1730.json"]

    edition = load_editions(settings.editions_dir)[0]
    assert len(edition.stories) == 1
    story = edition.stories[0]
    assert story.method == "extractive" and story.is_ai is False
    assert story.source_count == 2
    assert edition.run["sources_ok"] == 3
    assert edition.run["articles_fetched"] == 3 and edition.run["articles_fresh"] == 3
    assert edition.run["ai_stories"] == 0 and edition.run["extractive_stories"] == 1

    assert (settings.root / "public" / "index.html").is_file()
    story_html = (settings.root / "public" / "stories" / story.slug / "index.html").read_text(encoding="utf-8")
    assert "Headlines only" in story_html
    assert "Their headlines, side by side" in story_html
    assert TAMIL_1 in story_html
    # Extractive stories are never cached as if they were AI output.
    cache = json.loads(settings.cache_path.read_text(encoding="utf-8"))
    assert cache["entries"] == {}


def test_refresh_calls_llm_once_then_serves_from_cache(project, make_article, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    settings = Settings.load(root=project)
    articles = [
        make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota."),
        make_article("indian-express", TAMIL_2, "The appeal argues the High Court misread the 1950 order."),
    ]
    results = [fetch_result(settings.sources[0], articles[0]), fetch_result(settings.sources[1], articles[1])]
    patch_feeds(monkeypatch, results)
    instances: list = []
    monkeypatch.setattr("splitline.pipeline.LLMClient", make_auto_llm(instances))

    first = refresh(settings, now=NOW, render=True, log=SILENT)

    assert first.llm_enabled is True
    assert first.llm_calls == 1 and first.fallbacks == 0 and first.cached == 0
    assert len(instances) == 1 and instances[0].calls == 1
    story = first.edition.stories[0]
    assert story.is_ai is True
    assert story.analysis["method"] == "llm"
    assert story.analysis["model"] == settings.llm.model
    assert len(story.analysis["panels"]) == 2
    assert first.edition.run["ai_stories"] == 1
    assert first.edition.run["llm_calls"] == 1

    cache = json.loads(settings.cache_path.read_text(encoding="utf-8"))
    assert len(cache["entries"]) == 1
    story_html = (settings.root / "public" / "stories" / story.slug / "index.html").read_text(encoding="utf-8")
    assert "AI framing analysis" in story_html
    assert "Test framing" in story_html
    assert "Where they split" in story_html

    later = NOW + timedelta(hours=1)
    second = refresh(settings, now=later, render=True, log=SILENT)

    assert second.llm_calls == 0 and second.cached == 1 and second.fallbacks == 0
    assert sum(instance.calls for instance in instances) == 1  # no second API call
    assert second.edition.id == "2026-12-30-1830"
    assert second.edition.stories[0].slug == story.slug
    assert second.edition.run["cached_stories"] == 1
    assert edition_files(settings) == ["2026-12-30-1730.json", "2026-12-30-1830.json"]
    # The canonical story page is rendered once, archive lists both editions.
    story_pages = list((settings.root / "public" / "stories").glob("*/index.html"))
    assert len(story_pages) == 1
    archive_html = (settings.root / "public" / "archive" / "index.html").read_text(encoding="utf-8")
    assert archive_html.count("edition-row__main") == 2


def test_refresh_respects_per_run_budget(project, make_article, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MAX_STORIES_PER_RUN", "1")
    settings = Settings.load(root=project)
    results = [
        fetch_result(
            settings.sources[0],
            make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota."),
            make_article("the-hindu", RUPEE_1, "The rupee ended flat after the central bank kept rates unchanged."),
        ),
        fetch_result(
            settings.sources[1],
            make_article("indian-express", TAMIL_2, "The appeal argues the High Court misread the 1950 order."),
            make_article("indian-express", RUPEE_2, "The rupee held steady after the RBI left the key rate unchanged."),
        ),
    ]
    patch_feeds(monkeypatch, results)
    instances: list = []
    monkeypatch.setattr("splitline.pipeline.LLMClient", make_auto_llm(instances))

    result = refresh(settings, now=NOW, render=False, log=SILENT)

    assert len(result.edition.stories) == 2
    assert result.llm_calls == 1
    assert result.extractive == 1
    assert sum(1 for story in result.edition.stories if story.is_ai) == 1
    assert sum(instance.calls for instance in instances) == 1
    assert len(json.loads(settings.cache_path.read_text(encoding="utf-8"))["entries"]) == 1
    assert result.written == []


def test_refresh_stops_new_calls_when_daily_cap_is_reached(project, make_article, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MAX_STORIES_PER_DAY", "2")
    settings = Settings.load(root=project)
    settings.cache_path.parent.mkdir(parents=True)
    settings.cache_path.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": {
                    "earlier-1": {"created_at": "2026-12-30T08:00:00Z", "analysis": {"headline": "Earlier one"}},
                    "earlier-2": {"created_at": "2026-12-30T09:00:00Z", "analysis": {"headline": "Earlier two"}},
                },
            }
        ),
        encoding="utf-8",
    )
    results = [
        fetch_result(settings.sources[0], make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota.")),
        fetch_result(settings.sources[1], make_article("indian-express", TAMIL_2, "The appeal argues the High Court misread the 1950 order.")),
    ]
    patch_feeds(monkeypatch, results)
    instances: list = []
    monkeypatch.setattr("splitline.pipeline.LLMClient", make_auto_llm(instances))

    result = refresh(settings, now=NOW, render=False, log=SILENT)

    assert result.llm_calls == 0 and result.extractive == 1
    assert instances == []  # client never even constructed
    assert any("daily AI cap reached" in warning for warning in result.warnings)
    assert len(json.loads(settings.cache_path.read_text(encoding="utf-8"))["entries"]) == 2


def test_refresh_falls_back_when_llm_returns_garbage(project, make_article, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    settings = Settings.load(root=project)

    class GarbageLLM:
        def __init__(self, config):
            self.config = config

        def complete(self, system_prompt, user_prompt):
            return LLMResponse(content="I cannot help with that.", model=self.config.model, attempts=1)

    patch_feeds(
        monkeypatch,
        [
            fetch_result(settings.sources[0], make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota.")),
            fetch_result(settings.sources[1], make_article("indian-express", TAMIL_2, "The appeal argues the High Court misread the 1950 order.")),
        ],
    )
    monkeypatch.setattr("splitline.pipeline.LLMClient", GarbageLLM)

    result = refresh(settings, now=NOW, render=False, log=SILENT)

    assert result.llm_calls == 0 and result.fallbacks == 1
    assert result.edition.stories[0].method == "extractive"
    assert any("LLM fallback" in warning for warning in result.warnings)
    assert json.loads(settings.cache_path.read_text(encoding="utf-8"))["entries"] == {}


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
    patch_feeds(
        monkeypatch,
        [
            fetch_result(settings.sources[0], make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota.")),
            fetch_result(settings.sources[1], make_article("indian-express", TAMIL_2, "The appeal argues the High Court misread the 1950 order.")),
        ],
    )

    refresh(settings, now=NOW, use_llm=False, render=False, log=SILENT)

    assert edition_files(settings) == ["2026-12-30-1730.json"]


def test_refresh_raises_when_every_feed_fails(settings, monkeypatch):
    failed = [FetchResult(source=source, ok=False, error="HTTP 503") for source in settings.sources]
    patch_feeds(monkeypatch, failed)

    with pytest.raises(PipelineError):
        refresh(settings, now=NOW, use_llm=False, render=False, log=SILENT)

    assert edition_files(settings) == []
    assert not (settings.root / "public").exists()


def test_refresh_drops_stale_articles(settings, make_article, monkeypatch):
    stale = make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota.", published_at="2026-12-20T10:00:00Z")
    fresh = make_article("indian-express", TAMIL_2, "The appeal argues the High Court misread the 1950 order.")
    patch_feeds(monkeypatch, [fetch_result(settings.sources[0], stale), fetch_result(settings.sources[1], fresh)])

    result = refresh(settings, now=NOW, use_llm=False, render=False, log=SILENT)

    assert result.edition.run["articles_fetched"] == 2
    assert result.edition.run["articles_fresh"] == 1
    assert result.edition.stories == []
