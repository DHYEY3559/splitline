"""Configuration loading: TOML for the site and sources, environment for secrets."""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .textutil import MARK_SLOTS, mark_index, short_name

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_SITE_NAME = "Splitline"
DEFAULT_TAGLINE = "The same story, as India's newsrooms tell it."
DEFAULT_DESCRIPTION = (
    "Splitline compares how Indian news outlets frame the same story: "
    "shared ground, different angles, and a link to every original report."
)
DEFAULT_USER_AGENT = "SplitlineBot/0.1 (RSS reader; polite, low-volume polling)"
DEFAULT_MAX_STORIES_PER_EDITION = 12
DEFAULT_MIN_SOURCES = 2


def load_dotenv(path: Path) -> None:
    """Load KEY=VALUE pairs from a .env file without overriding real env vars."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _valid_http_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


@dataclass(frozen=True)
class SiteConfig:
    name: str = DEFAULT_SITE_NAME
    tagline: str = DEFAULT_TAGLINE
    description: str = DEFAULT_DESCRIPTION
    contact_email: str = ""
    repository_url: str = ""
    site_url: str = ""


@dataclass(frozen=True)
class SourceConfig:
    id: str
    name: str
    feed: str
    homepage: str
    category: str
    language: str = "en"
    short: str = ""
    tone: int = 0

    @property
    def mark_class(self) -> str:
        return f"mark--{self.tone % MARK_SLOTS}"


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout_seconds: float = 120.0
    max_stories_per_run: int = 4
    max_stories_per_day: int = 12
    temperature: float = 0.6
    top_p: float = 0.95
    max_output_tokens: int = 3000
    max_attempts: int = 3
    reasoning_effort: str = ""
    extra_body: dict[str, Any] = field(default_factory=dict)
    enabled: bool = False


def _env_bool(name: str, default: bool = False) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_json_object(name: str) -> dict[str, Any]:
    raw = _env(name)
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


@dataclass(frozen=True)
class Settings:
    root: Path
    site: SiteConfig
    sources: tuple[SourceConfig, ...]
    llm: LLMConfig
    content_dir: Path
    public_dir: Path
    template_dir: Path
    static_dir: Path
    retention_days: int = 14
    max_story_age_hours: int = 48
    cluster_window_hours: int = 36
    max_articles_per_story: int = 8
    max_stories_per_edition: int = DEFAULT_MAX_STORIES_PER_EDITION
    min_sources: int = DEFAULT_MIN_SOURCES
    user_agent: str = DEFAULT_USER_AGENT

    @property
    def editions_dir(self) -> Path:
        return self.content_dir / "editions"

    @property
    def cache_path(self) -> Path:
        return self.content_dir / "cache" / "llm.json"

    @classmethod
    def load(
        cls,
        root: str | Path | None = None,
        sources_path: str | Path | None = None,
    ) -> "Settings":
        root_path = Path(root or _env("SPLITLINE_ROOT") or Path.cwd()).resolve()
        load_dotenv(root_path / ".env")

        config_path = Path(sources_path or root_path / "config" / "sources.toml")
        if not config_path.is_file():
            raise FileNotFoundError(
                f"Source registry not found at {config_path}. "
                "Run Splitline from the project root or pass --sources."
            )
        raw: dict[str, Any] = tomllib.loads(config_path.read_text(encoding="utf-8"))

        site_raw = raw.get("site", {})
        site = SiteConfig(
            name=str(site_raw.get("name") or DEFAULT_SITE_NAME),
            tagline=str(site_raw.get("tagline") or DEFAULT_TAGLINE),
            description=str(site_raw.get("description") or DEFAULT_DESCRIPTION),
            contact_email=_env("CONTACT_EMAIL") or str(site_raw.get("contact_email") or ""),
            repository_url=str(site_raw.get("repository_url") or ""),
            site_url=(_env("SITE_URL") or str(site_raw.get("site_url") or "")).rstrip("/"),
        )

        sources: list[SourceConfig] = []
        seen: set[str] = set()
        for index, item in enumerate(raw.get("sources", [])):
            source_id = str(item.get("id") or "").strip().lower()
            name = str(item.get("name") or "").strip()
            feed = str(item.get("feed") or "").strip()
            homepage = str(item.get("homepage") or "").strip()
            if not source_id or not name:
                raise ValueError(f"Source #{index + 1} needs an id and a name.")
            if source_id in seen:
                raise ValueError(f"Duplicate source id: {source_id}")
            if not _valid_http_url(feed):
                raise ValueError(f"Source {source_id!r} has an invalid feed URL: {feed!r}")
            if homepage and not _valid_http_url(homepage):
                raise ValueError(f"Source {source_id!r} has an invalid homepage: {homepage!r}")
            seen.add(source_id)
            raw_tone = item.get("tone")
            try:
                tone = int(raw_tone) % MARK_SLOTS if raw_tone is not None else mark_index(source_id)
            except (TypeError, ValueError):
                tone = mark_index(source_id)
            sources.append(
                SourceConfig(
                    id=source_id,
                    name=name,
                    feed=feed,
                    homepage=homepage,
                    category=str(item.get("category") or "Other").strip(),
                    language=str(item.get("language") or "en").strip().lower(),
                    short=str(item.get("short") or "").strip() or short_name(name),
                    tone=tone,
                )
            )
        if not sources:
            raise ValueError("The source registry has no outlets configured.")

        api_key = _env("LLM_API_KEY") or _env("NVIDIA_API_KEY")
        disabled = _env_bool("SPLITLINE_DISABLE_LLM")
        extra_body = _env_json_object("LLM_EXTRA_BODY")
        reasoning_effort = _env("LLM_REASONING_EFFORT")
        if reasoning_effort:
            extra_body.setdefault("reasoning_effort", reasoning_effort)
        llm = LLMConfig(
            api_key=api_key,
            base_url=(_env("LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/"),
            model=_env("LLM_MODEL") or DEFAULT_MODEL,
            timeout_seconds=max(10.0, _env_float("LLM_TIMEOUT_SECONDS", 120.0)),
            max_stories_per_run=max(0, _env_int("LLM_MAX_STORIES_PER_RUN", 4)),
            max_stories_per_day=max(0, _env_int("LLM_MAX_STORIES_PER_DAY", 12)),
            temperature=_env_float("LLM_TEMPERATURE", 0.6),
            top_p=_env_float("LLM_TOP_P", 0.95),
            max_output_tokens=max(512, _env_int("LLM_MAX_OUTPUT_TOKENS", 3000)),
            max_attempts=max(1, min(5, _env_int("LLM_MAX_ATTEMPTS", 3))),
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
            enabled=bool(api_key) and not disabled,
        )

        return cls(
            root=root_path,
            site=site,
            sources=tuple(sources),
            llm=llm,
            content_dir=root_path / "content",
            public_dir=root_path / "public",
            template_dir=PACKAGE_DIR / "templates",
            static_dir=PACKAGE_DIR / "static",
            retention_days=max(1, _env_int("RETENTION_DAYS", 14)),
            max_story_age_hours=max(6, _env_int("MAX_STORY_AGE_HOURS", 48)),
            cluster_window_hours=max(6, _env_int("CLUSTER_WINDOW_HOURS", 36)),
            max_articles_per_story=max(2, _env_int("MAX_ARTICLES_PER_STORY", 8)),
            max_stories_per_edition=max(1, _env_int("MAX_STORIES_PER_EDITION", DEFAULT_MAX_STORIES_PER_EDITION)),
            min_sources=max(2, _env_int("MIN_SOURCES_PER_STORY", DEFAULT_MIN_SOURCES)),
            user_agent=_env("SPLITLINE_USER_AGENT") or DEFAULT_USER_AGENT,
        )
