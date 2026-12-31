"""Data that crosses module boundaries: articles, stories and editions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlparse

IST = timezone(timedelta(hours=5, minutes=30), name="IST")


def iso_utc(dt: datetime) -> str:
    """UTC timestamp with second precision, e.g. 2026-12-30T09:15:00Z."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_dt(value: str) -> datetime:
    """Parse an ISO-8601 timestamp and return it in UTC."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


@dataclass
class Article:
    source_id: str
    source_name: str
    title: str
    url: str
    excerpt: str
    published_at: str
    category: str = "Other"
    language: str = "en"
    wire_copy: bool = False
    tone: int = 0

    @property
    def published_dt(self) -> datetime:
        return parse_dt(self.published_at)

    @property
    def domain(self) -> str:
        host = urlparse(self.url).netloc.lower()
        return host[4:] if host.startswith("www.") else host

    @property
    def mark_class(self) -> str:
        return f"mark--{self.tone % 6}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_name": self.source_name,
            "title": self.title,
            "url": self.url,
            "excerpt": self.excerpt,
            "published_at": self.published_at,
            "category": self.category,
            "language": self.language,
            "wire_copy": self.wire_copy,
            "tone": self.tone,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Article":
        return cls(
            source_id=str(data["source_id"]),
            source_name=str(data["source_name"]),
            title=str(data["title"]),
            url=str(data["url"]),
            excerpt=str(data.get("excerpt", "")),
            published_at=str(data["published_at"]),
            category=str(data.get("category", "Other")),
            language=str(data.get("language", "en")),
            wire_copy=bool(data.get("wire_copy", False)),
            tone=int(data.get("tone", 0)) % 6,
        )


@dataclass
class Story:
    slug: str
    edition: str
    analysis: dict[str, Any]
    articles: list[Article]
    created_at: str

    @property
    def headline(self) -> str:
        return str(self.analysis["headline"])

    @property
    def method(self) -> str:
        return str(self.analysis.get("method", "extractive"))

    @property
    def is_ai(self) -> bool:
        return self.method in ("llm", "deterministic")

    @property
    def source_count(self) -> int:
        return len({article.source_id for article in self.articles})

    @property
    def independent_source_count(self) -> int:
        return max(1, len({a.source_id for a in self.articles if not a.wire_copy}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "edition": self.edition,
            "analysis": self.analysis,
            "articles": [article.to_dict() for article in self.articles],
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Story":
        return cls(
            slug=str(data["slug"]),
            edition=str(data["edition"]),
            analysis=dict(data["analysis"]),
            articles=[Article.from_dict(item) for item in data.get("articles", [])],
            created_at=str(data.get("created_at") or ""),
        )


@dataclass
class Edition:
    id: str
    generated_at: str
    generated_at_ist: str
    stories: list[Story] = field(default_factory=list)
    run: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "generated_at": self.generated_at,
            "generated_at_ist": self.generated_at_ist,
            "stories": [story.to_dict() for story in self.stories],
            "run": self.run,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Edition":
        return cls(
            id=str(data["id"]),
            generated_at=str(data["generated_at"]),
            generated_at_ist=str(data.get("generated_at_ist") or data["generated_at"]),
            stories=[Story.from_dict(item) for item in data.get("stories", [])],
            run=dict(data.get("run") or {}),
        )

    @property
    def ai_story_count(self) -> int:
        return sum(1 for story in self.stories if story.is_ai)

    @property
    def source_count(self) -> int:
        return len({article.source_id for story in self.stories for article in story.articles})
