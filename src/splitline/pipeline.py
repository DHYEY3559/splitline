"""One refresh run: fetch feeds, cluster stories, analyse, save edition, render."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from .analysis import (
    PROMPT_VERSION,
    analyze_articles,
    cache_key,
    llm_calls_on_day,
    load_cache,
    save_cache,
)
from .cluster import DEFAULT_THRESHOLD, build_clusters
from .config import Settings
from .feeds import fetch_all
from .llm import LLMClient
from .models import IST, Article, Edition, Story, iso_utc, parse_dt
from .textutil import slugify

MAX_FUTURE_SKEW = timedelta(hours=6)


class PipelineError(RuntimeError):
    """The run could not produce an edition (for example, every feed failed)."""


@dataclass
class RefreshResult:
    edition: Edition
    edition_path: Path
    llm_enabled: bool = False
    llm_calls: int = 0
    llm_failures: int = 0
    cached: int = 0
    fallbacks: int = 0
    extractive: int = 0
    duration_seconds: float = 0.0
    written: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def edition_id_for(moment: datetime) -> str:
    return moment.astimezone(IST).strftime("%Y-%m-%d-%H%M")


def story_slug(analysis: dict[str, Any], articles: list[Article]) -> str:
    """Readable slug + short hash of the earliest article's URL (stable as coverage grows)."""
    anchor = min(articles, key=lambda article: (article.published_at, article.url))
    digest = hashlib.sha1(anchor.url.encode("utf-8")).hexdigest()[:8]
    return f"{slugify(str(analysis['headline']), 60)}-{digest}"


def load_editions(editions_dir: Path) -> list[Edition]:
    editions: list[Edition] = []
    if not editions_dir.is_dir():
        return editions
    for path in sorted(editions_dir.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            editions.append(Edition.from_dict(raw))
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    editions.sort(key=lambda edition: parse_dt(edition.generated_at), reverse=True)
    return editions


def prune_editions(editions_dir: Path, *, now: datetime, retention_days: int) -> list[Edition]:
    cutoff = now - timedelta(days=retention_days)
    kept: list[Edition] = []
    if not editions_dir.is_dir():
        return kept
    for path in sorted(editions_dir.glob("*.json")):
        try:
            edition = Edition.from_dict(json.loads(path.read_text(encoding="utf-8")))
            generated = parse_dt(edition.generated_at)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
        if generated < cutoff:
            try:
                path.unlink()
            except OSError:
                pass
            continue
        kept.append(edition)
    kept.sort(key=lambda edition: parse_dt(edition.generated_at), reverse=True)
    return kept


def _fresh_articles(articles: list[Article], now: datetime, max_age_hours: int) -> list[Article]:
    oldest = now - timedelta(hours=max_age_hours)
    newest = now + MAX_FUTURE_SKEW
    fresh: list[Article] = []
    for article in articles:
        try:
            published = article.published_dt
        except ValueError:
            continue
        if oldest <= published <= newest:
            fresh.append(article)
    return fresh


def refresh(
    settings: Settings,
    *,
    now: datetime | None = None,
    use_llm: bool | None = None,
    render: bool = True,
    log: Callable[[str], None] = print,
) -> RefreshResult:
    started = time.monotonic()
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_iso = iso_utc(now)
    llm_on = settings.llm.enabled if use_llm is None else bool(use_llm and settings.llm.enabled)
    warnings: list[str] = []

    log(f"Fetching {len(settings.sources)} feeds...")
    fetch_results = fetch_all(settings.sources, settings.user_agent, now=now)
    failed = [result for result in fetch_results if not result.ok]
    articles: list[Article] = []
    for result in fetch_results:
        if result.ok:
            articles.extend(result.articles)
        else:
            warnings.append(f"{result.source.name}: {result.error}")
    fetched_count = len(articles)
    for failure in failed:
        log(f"  ! {failure.source.name}: {failure.error}")

    fresh = _fresh_articles(articles, now, settings.max_story_age_hours)
    log(
        f"Fetched {fetched_count} articles from {len(settings.sources) - len(failed)}/{len(settings.sources)} feeds "
        f"({len(fresh)} within {settings.max_story_age_hours}h)."
    )
    if not fetch_results or not any(result.ok for result in fetch_results):
        raise PipelineError("Every feed failed; keeping the previous edition untouched.")

    clusters = build_clusters(
        fresh,
        window_hours=float(settings.cluster_window_hours),
        threshold=DEFAULT_THRESHOLD,
        max_articles=settings.max_articles_per_story,
        min_sources=settings.min_sources,
    )
    clusters_found = len(clusters)
    clusters = clusters[: settings.max_stories_per_edition]
    log(f"Clustered into {clusters_found} multi-outlet stories; publishing {len(clusters)}.")

    cache = load_cache(settings.cache_path)
    daily_calls = llm_calls_on_day(cache, now)
    calls_this_run = 0
    llm_client: LLMClient | None = None
    if llm_on and settings.llm.max_stories_per_run > 0:
        if daily_calls >= settings.llm.max_stories_per_day:
            log(
                f"Daily AI cap reached ({daily_calls}/{settings.llm.max_stories_per_day} for today, IST); "
                "new stories will use the extractive fallback."
            )
            warnings.append("daily AI cap reached")
        else:
            llm_client = LLMClient(settings.llm)
            log(
                f"AI headline desk: {settings.llm.model} via {settings.llm.base_url} "
                f"(run budget {settings.llm.max_stories_per_run}, used today {daily_calls}/{settings.llm.max_stories_per_day})."
            )
    elif not llm_on:
        log("AI headline desk disabled (no key or --no-llm); using extractive fallback only.")

    edition_id = edition_id_for(now)
    edition_ist = now.astimezone(IST).isoformat(timespec="minutes")
    stories: list[Story] = []
    used_slugs: set[str] = set()
    llm_calls = 0
    cached = 0
    fallbacks = 0
    extractive = 0

    for position, cluster in enumerate(clusters, start=1):
        key = cache_key(cluster.articles, settings.llm.model)
        has_cached = key in cache.get("entries", {})
        allow_call = (
            llm_client is not None
            and not has_cached
            and calls_this_run < settings.llm.max_stories_per_run
            and daily_calls + calls_this_run < settings.llm.max_stories_per_day
        )
        outcome = analyze_articles(
            cluster.articles,
            llm=llm_client,
            cache=cache,
            allow_call=allow_call,
            window_hours=float(settings.cluster_window_hours),
            now=now,
            model=settings.llm.model,
            log=log,
        )
        if outcome.status == "llm":
            llm_calls += 1
            calls_this_run += 1
        elif outcome.status == "cached":
            cached += 1
        elif outcome.status == "fallback":
            fallbacks += 1
            warnings.append(f"LLM fallback: {outcome.detail}")
        else:
            extractive += 1

        slug = story_slug(outcome.analysis, cluster.articles)
        if slug in used_slugs:
            slug = f"{slug}-{position}"
        used_slugs.add(slug)
        stories.append(
            Story(
                slug=slug,
                edition=edition_id,
                analysis=outcome.analysis,
                articles=list(cluster.articles),
                created_at=now_iso,
            )
        )
        label = {"llm": "AI", "cached": "cached", "fallback": "fallback", "extractive": "extractive"}[outcome.status]
        log(
            f"  [{position:02d}] [{label}] {outcome.analysis['headline']} "
            f"({len({a.source_id for a in cluster.articles})} outlets)"
        )

    sources_ok = len(settings.sources) - len(failed)
    run_stats: dict[str, Any] = {
        "sources_total": len(settings.sources),
        "sources_ok": sources_ok,
        "sources_failed": [
            {"id": result.source.id, "name": result.source.name, "error": result.error} for result in failed
        ],
        "articles_fetched": fetched_count,
        "articles_fresh": len(fresh),
        "clusters_found": clusters_found,
        "stories_published": len(stories),
        "ai_stories": sum(1 for story in stories if story.is_ai),
        "cached_stories": cached,
        "fallback_stories": fallbacks,
        "extractive_stories": extractive,
        "llm_enabled": llm_on,
        "llm_calls": llm_calls,
        "llm_failures": fallbacks,
        "llm_model": settings.llm.model if llm_on else "",
        "prompt_version": PROMPT_VERSION,
        "warnings": warnings[:12],
    }
    edition = Edition(
        id=edition_id,
        generated_at=now_iso,
        generated_at_ist=edition_ist,
        stories=stories,
        run=run_stats,
    )

    settings.editions_dir.mkdir(parents=True, exist_ok=True)
    edition_path = settings.editions_dir / f"{edition_id}.json"
    edition_path.write_text(
        json.dumps(edition.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Prune only after the new edition is safely on disk.
    editions = prune_editions(settings.editions_dir, now=now, retention_days=settings.retention_days)
    if edition_id not in {item.id for item in editions}:
        editions.insert(0, edition)
    save_cache(settings.cache_path, cache, now=now, retention_days=settings.retention_days)

    written: list[Path] = []
    if render:
        from .render import render_site

        written = render_site(settings, editions, now=now)
        log(f"Rendered {len(written)} files into {settings.public_dir}.")

    duration = round(time.monotonic() - started, 1)
    log(
        f"Edition {edition_id}: {len(stories)} stories "
        f"({run_stats['ai_stories']} AI, {cached} cached, {fallbacks} fallback, {extractive} extractive) "
        f"in {duration}s. Kept {len(editions)} edition(s)."
    )
    return RefreshResult(
        edition=edition,
        edition_path=edition_path,
        llm_enabled=llm_on,
        llm_calls=llm_calls,
        llm_failures=fallbacks,
        cached=cached,
        fallbacks=fallbacks,
        extractive=extractive,
        duration_seconds=duration,
        written=written,
        warnings=warnings,
    )
