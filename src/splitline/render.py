"""Static site renderer: Jinja2 templates -> plain HTML in public/, no client JS."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from xml.sax.saxutils import escape as xml_escape, quoteattr as xml_quoteattr

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .analysis import SLOT_PAPERS, THEME_ANGLES, THEME_SLOTS, theme_slot_for
from .config import Settings, SourceConfig
from .models import IST, Article, Edition, Story, parse_dt

GENERATOR_NOTE = "Splitline static renderer"
FEED_ENTRY_LIMIT = 40


# ---------------------------------------------------------------------------
# Formatting helpers used by templates
# ---------------------------------------------------------------------------


def _to_dt(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    try:
        return parse_dt(str(value))
    except (TypeError, ValueError):
        return None


def _ist(value: Any) -> datetime | None:
    dt = _to_dt(value)
    return dt.astimezone(IST) if dt else None


def _clock12(dt: datetime) -> str:
    hour = dt.hour % 12 or 12
    return f"{hour}:{dt.minute:02d} {'am' if dt.hour < 12 else 'pm'}"


def filter_ist_datetime(value: Any) -> str:
    dt = _ist(value)
    return f"{dt.day} {dt.strftime('%b %Y')}, {_clock12(dt)} IST" if dt else ""


def filter_ist_time(value: Any) -> str:
    dt = _ist(value)
    return f"{_clock12(dt)} IST" if dt else ""


def filter_ist_long_date(value: Any) -> str:
    dt = _ist(value)
    return f"{dt.strftime('%A')}, {dt.day} {dt.strftime('%B %Y')}" if dt else ""


def filter_ist_day_date(value: Any) -> str:
    dt = _ist(value)
    return f"{dt.day} {dt.strftime('%b %Y')}" if dt else ""


def filter_ist_clock(value: Any) -> str:
    dt = _ist(value)
    return f"{dt.hour:02d}:{dt.minute:02d}" if dt else ""


def filter_ago(value: Any, now: Any = None) -> str:
    dt = _to_dt(value)
    if dt is None:
        return ""
    reference = _to_dt(now) or datetime.now(timezone.utc)
    seconds = (reference - dt).total_seconds()
    if seconds < 90:
        return "just now"
    minutes = seconds / 60
    if minutes < 60:
        return f"{int(minutes)}m ago"
    hours = minutes / 60
    if hours < 24:
        return f"{int(hours)}h ago"
    days = hours / 24
    if days < 14:
        return f"{int(days)}d ago"
    return f"{int(days // 7)}w ago"


def filter_domain(url: str) -> str:
    try:
        host = urlparse(url or "").netloc.lower()
    except ValueError:
        return ""
    host = host[4:] if host.startswith("www.") else host
    return host or "source"


def filter_initials(name: str) -> str:
    return "".join(word[0] for word in (name or "").split() if word)[:2].upper()


# ---------------------------------------------------------------------------
# View models
# ---------------------------------------------------------------------------


def source_cards(sources: tuple[SourceConfig, ...]) -> dict[str, dict[str, Any]]:
    return {
        source.id: {
            "id": source.id,
            "name": source.name,
            "short": source.short,
            "tone": source.tone,
            "mark_class": source.mark_class,
            "homepage": source.homepage,
            "category": source.category,
            "feed": source.feed,
        }
        for source in sources
    }


def article_dict(article: Article, sources: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "source_id": article.source_id,
        "source": sources.get(article.source_id, {"name": article.source_name, "short": "?", "mark_class": article.mark_class}),
        "source_name": article.source_name,
        "title": article.title,
        "url": article.url,
        "excerpt": article.excerpt,
        "published_at": article.published_at,
        "category": article.category,
        "wire_copy": article.wire_copy,
        "mark_class": article.mark_class,
        "domain": filter_domain(article.url),
    }


def story_view(story: Story, sources: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_source = {article.source_id: article for article in story.articles}
    views_by_source = {article.source_id: article_dict(article, sources) for article in story.articles}
    analysis = story.analysis

    panels: list[dict[str, Any]] = []
    for panel in analysis.get("panels", []) or []:
        source = sources.get(panel.get("source_id", ""))
        article = views_by_source.get(panel.get("source_id", ""))
        if not source or not article:
            continue
        panels.append(
            {
                "source": source,
                "label": panel.get("label", ""),
                "gist": panel.get("gist", ""),
                "quote": panel.get("quote", ""),
                "quote_from": panel.get("quote_from", "excerpt"),
                "article": article,
            }
        )

    facts: list[dict[str, Any]] = []
    for fact in analysis.get("shared_facts", []) or []:
        citations = []
        for source_id in fact.get("sources", []) or []:
            source = sources.get(source_id)
            if not source:
                continue
            citations.append({"source": source, "article": views_by_source.get(source_id)})
        if citations:
            facts.append({"fact": fact.get("fact", ""), "citations": citations})

    panel_sources = {panel["source"]["id"] for panel in panels}
    articles = [views_by_source[article.source_id] for article in story.articles]
    unpanelled = [view for view in articles if view["source_id"] not in panel_sources]
    is_ai = story.is_ai and bool(panels)
    return {
        "story": story,
        "analysis": analysis,
        "panels": panels,
        "facts": facts if is_ai else [],
        "articles": articles,
        "unpanelled": unpanelled if is_ai else [],
        "independent_count": story.independent_source_count,
        "is_ai": is_ai,
        "outlets": [sources[article.source_id] for article in story.articles if article.source_id in sources],
        "updated_at": story.created_at,
    }


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------


class SiteRenderer:
    def __init__(
        self,
        settings: Settings,
        editions: list[Edition],
        *,
        now: datetime,
    ) -> None:
        self.settings = settings
        self.editions = sorted(editions, key=lambda edition: parse_dt(edition.generated_at), reverse=True)
        self.now = now
        self.site = settings.site
        self.base_url = settings.site.site_url.rstrip("/")
        self.sources = source_cards(settings.sources)
        self.env = Environment(
            loader=FileSystemLoader(str(settings.template_dir)),
            autoescape=select_autoescape(["html", "xml"]),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self.env.filters.update(
            {
                "ist_datetime": filter_ist_datetime,
                "ist_time": filter_ist_time,
                "ist_long_date": filter_ist_long_date,
                "ist_day_date": filter_ist_day_date,
                "ist_clock": filter_ist_clock,
                "ago": filter_ago,
                "domain": filter_domain,
                "initials": filter_initials,
            }
        )

        # Newest version of each story wins the canonical page.
        self.canonical: dict[str, tuple[Story, Edition]] = {}
        for edition in self.editions:
            for story in edition.stories:
                self.canonical.setdefault(story.slug, (story, edition))
        self.latest = self.editions[0] if self.editions else None
        self.written: list[tuple[str, Path]] = []

    # -- helpers ---------------------------------------------------------

    def absolute(self, path: str) -> str:
        if not self.base_url:
            return ""
        return f"{self.base_url}/{path.lstrip('/')}"

    def relative_url(self, path: str) -> str:
        return f"/{path.lstrip('/')}" if self.base_url else path

    def _theme_context(self, edition: Edition | None) -> dict[str, Any]:
        """Colour-theme classes for a page; old editions fall back to slot + general."""
        slot: str = "morning"
        angle: str = "general"
        if edition is not None:
            run = edition.run or {}
            stored_slot = run.get("theme_slot")
            stored_angle = run.get("theme_angle")
            if stored_slot in THEME_SLOTS:
                slot = str(stored_slot)
            else:
                try:
                    slot = theme_slot_for(parse_dt(edition.generated_at))
                except (TypeError, ValueError):
                    slot = "morning"
            if stored_angle in THEME_ANGLES:
                angle = str(stored_angle)
        return {
            "theme_slot": slot,
            "theme_angle": angle,
            "theme_class": f"slot-{slot} angle-{angle}",
            "theme_paper": SLOT_PAPERS[slot],
        }

    def _base_context(self, *, root: str, nav: str, page_title: str, page_description: str, canonical: str = "", og_type: str = "website") -> dict[str, Any]:
        return {
            "site": self.site,
            "sources": self.sources,
            "root": root,
            "nav": nav,
            "now": self.now,
            "latest_edition": self.latest,
            "page_title": page_title,
            "page_description": page_description,
            "canonical": canonical,
            "og_type": og_type,
            "base_url": self.base_url,
            "window_hours": self.settings.cluster_window_hours,
            "source_count": len(self.settings.sources),
            "retention_days": self.settings.retention_days,
            **self._theme_context(self.latest),
        }

    def _write(self, tmp_root: Path, rel: str, html: str) -> None:
        target = tmp_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(html, encoding="utf-8")
        self.written.append((rel, self.settings.public_dir / rel))

    # -- pages -----------------------------------------------------------

    def render_home(self, tmp_root: Path) -> None:
        views: list[dict[str, Any]] = []
        if self.latest is not None:
            views = [story_view(story, self.sources) for story in self.latest.stories]
        lead = views[0] if views else None
        more = views[1:]
        context = self._base_context(
            root=".",
            nav="today",
            page_title=f"{self.site.name} — {self.site.tagline}",
            page_description=self.site.description,
            canonical=self.absolute(""),
        )
        context.update({"edition": self.latest, "lead": lead, "more": more, "story_total": len(views)})
        self._write(tmp_root, "index.html", self.env.get_template("index.html").render(**context))

    def render_story(self, tmp_root: Path, story: Story, edition: Edition) -> None:
        view = story_view(story, self.sources)
        related = [
            story_view(other, self.sources)
            for other in edition.stories
            if other.slug != story.slug and other.slug in self.canonical
        ][:3]
        description = story.analysis.get("split") or self.site.description
        context = self._base_context(
            root="../..",
            nav="today",
            page_title=f"{story.headline} · {self.site.name}",
            page_description=str(description),
            canonical=self.absolute(f"stories/{story.slug}/"),
            og_type="article",
        )
        context.update(
            {
                "view": view,
                "related": related,
                "edition": edition,
                "description": str(description),
                **self._theme_context(edition),
            }
        )
        self._write(
            tmp_root,
            f"stories/{story.slug}/index.html",
            self.env.get_template("story.html").render(**context),
        )

    def render_archive(self, tmp_root: Path) -> None:
        context = self._base_context(
            root="..",
            nav="archive",
            page_title=f"Archive · {self.site.name}",
            page_description=f"Every edition of {self.site.name}: India's news stories compared across outlets.",
            canonical=self.absolute("archive/"),
        )
        context.update({"editions": self.editions})
        self._write(tmp_root, "archive/index.html", self.env.get_template("archive.html").render(**context))

    def render_edition(self, tmp_root: Path, edition: Edition) -> None:
        views = [story_view(story, self.sources) for story in edition.stories]
        theme = self._theme_context(edition)
        slot = theme["theme_slot"]
        angle = theme["theme_angle"]
        if angle != "general":
            page_title = (
                f"{slot.title()} {angle} edition — {filter_ist_day_date(edition.generated_at)}"
                f" · {self.site.name}"
            )
            page_description = (
                f"A {slot} edition led by {angle} coverage: stories compared in the "
                f"{filter_ist_datetime(edition.generated_at)} edition of {self.site.name}."
            )
        else:
            page_title = f"Edition {filter_ist_day_date(edition.generated_at)}, {filter_ist_time(edition.generated_at)} · {self.site.name}"
            page_description = f"Stories compared in the {filter_ist_datetime(edition.generated_at)} edition of {self.site.name}."
        context = self._base_context(
            root="../..",
            nav="archive",
            page_title=page_title,
            page_description=page_description,
            canonical=self.absolute(f"editions/{edition.id}/"),
        )
        context.update({"edition": edition, "views": views, **theme})
        self._write(
            tmp_root,
            f"editions/{edition.id}/index.html",
            self.env.get_template("edition.html").render(**context),
        )

    def render_about(self, tmp_root: Path) -> None:
        context = self._base_context(
            root="..",
            nav="about",
            page_title=f"About · {self.site.name}",
            page_description=f"How {self.site.name} compares Indian news coverage: RSS in, verified framing analysis out, links to every original report.",
            canonical=self.absolute("about/"),
        )
        context.update({"source_list": list(self.settings.sources), "llm_model": self.settings.llm.model})
        self._write(tmp_root, "about/index.html", self.env.get_template("about.html").render(**context))

    # -- machine files ---------------------------------------------------

    def render_robots(self, tmp_root: Path) -> None:
        lines = ["User-agent: *", "Allow: /"]
        if self.base_url:
            lines += ["", f"Sitemap: {self.absolute('sitemap.xml')}"]
        self._write(tmp_root, "robots.txt", "\n".join(lines) + "\n")

    def render_sitemap(self, tmp_root: Path) -> None:
        if not self.base_url:
            return
        entries: list[tuple[str, str]] = [
            (self.absolute(""), self.latest.generated_at if self.latest else ""),
            (self.absolute("archive/"), self.latest.generated_at if self.latest else ""),
            (self.absolute("about/"), ""),
        ]
        for edition in self.editions:
            entries.append((self.absolute(f"editions/{edition.id}/"), edition.generated_at))
        for slug, (story, _) in self.canonical.items():
            entries.append((self.absolute(f"stories/{slug}/"), story.created_at))
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
        ]
        for loc, lastmod in entries:
            lines.append("  <url>")
            lines.append(f"    <loc>{xml_escape(loc)}</loc>")
            if lastmod:
                try:
                    lines.append(f"    <lastmod>{parse_dt(lastmod).date().isoformat()}</lastmod>")
                except ValueError:
                    pass
            lines.append("  </url>")
        lines.append("</urlset>")
        self._write(tmp_root, "sitemap.xml", "\n".join(lines) + "\n")

    def render_feed(self, tmp_root: Path) -> None:
        if not self.base_url:
            return
        updated = self.latest.generated_at if self.latest else self.now.isoformat()
        feed_url = self.absolute("feed.xml")
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<feed xmlns="http://www.w3.org/2005/Atom">',
            f"  <title>{xml_escape(self.site.name + ' — ' + self.site.tagline)}</title>",
            f"  <subtitle>{xml_escape(self.site.description)}</subtitle>",
            f"  <id>{xml_escape(self.base_url + '/')}</id>",
            f'  <link rel="self" type="application/atom+xml" href={xml_quoteattr(feed_url)}/>',
            f'  <link rel="alternate" type="text/html" href={xml_quoteattr(self.base_url + "/")}/>',
            f"  <updated>{xml_escape(_rfc3339(updated))}</updated>",
            f"  <author><name>{xml_escape(self.site.name)}</name></author>",
        ]
        for index, (slug, (story, _)) in enumerate(self.canonical.items()):
            if index >= FEED_ENTRY_LIMIT:
                break
            link = self.absolute(f"stories/{slug}/")
            lines += [
                "  <entry>",
                f"    <title>{xml_escape(story.headline)}</title>",
                f'    <link rel="alternate" type="text/html" href={xml_quoteattr(link)}/>',
                f"    <id>{xml_escape(link)}</id>",
                f"    <updated>{xml_escape(_rfc3339(story.created_at))}</updated>",
                f"    <summary>{xml_escape(str(story.analysis.get('split', '')))}</summary>",
                "  </entry>",
            ]
        lines.append("</feed>")
        self._write(tmp_root, "feed.xml", "\n".join(lines) + "\n")

    # -- orchestration ---------------------------------------------------

    def render_all(self, tmp_root: Path) -> None:
        for slug, (story, edition) in self.canonical.items():
            self.render_story(tmp_root, story, edition)
        self.render_home(tmp_root)
        self.render_archive(tmp_root)
        for edition in self.editions:
            self.render_edition(tmp_root, edition)
        self.render_about(tmp_root)
        context = self._base_context(
            root=".",
            nav="",
            page_title=f"Page not found · {self.site.name}",
            page_description="That page is not on the desk.",
        )
        self._write(tmp_root, "404.html", self.env.get_template("404.html").render(**context))
        self.render_sitemap(tmp_root)
        self.render_feed(tmp_root)
        self.render_robots(tmp_root)


def _rfc3339(value: str) -> str:
    try:
        return parse_dt(value).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        return value


def render_site(settings: Settings, editions: list[Edition], *, now: datetime | None = None) -> list[Path]:
    """Render every page into a fresh directory, then swap it in for public/."""
    now = now or datetime.now(timezone.utc)
    tmp_root = settings.root / ".public-tmp"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True)

    if settings.static_dir.is_dir():
        shutil.copytree(settings.static_dir, tmp_root / "static")

    renderer = SiteRenderer(settings, editions, now=now)
    renderer.render_all(tmp_root)

    # Copy any root-level extras (e.g. search-engine verification files)
    # from <root>/extras/ so they survive every rebuild.
    extras_dir = settings.root / "extras"
    if extras_dir.is_dir():
        for extra in sorted(extras_dir.iterdir()):
            if extra.is_file():
                shutil.copy2(extra, tmp_root / extra.name)

    public_dir = settings.public_dir
    if public_dir.exists():
        shutil.rmtree(public_dir)
    tmp_root.rename(public_dir)

    written: list[Path] = [public_dir / rel for rel, _ in renderer.written]
    static_target = public_dir / "static"
    if static_target.is_dir():
        written.extend(path for path in sorted(static_target.rglob("*")) if path.is_file())
    return written
