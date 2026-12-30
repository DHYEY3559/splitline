from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from splitline.config import Settings
from splitline.models import Article

SOURCES_TOML = """
[site]
name = "Splitline"
tagline = "The same story, as India's newsrooms tell it."
description = "Test description for the comparison desk."
contact_email = "desk@example.com"
repository_url = "https://github.com/example/splitline"

[[sources]]
id = "the-hindu"
name = "The Hindu"
short = "TH"
tone = 0
homepage = "https://www.thehindu.com/"
feed = "https://www.thehindu.com/feed"
category = "National"

[[sources]]
id = "indian-express"
name = "Indian Express"
short = "IE"
tone = 1
homepage = "https://indianexpress.com/"
feed = "https://indianexpress.com/feed"
category = "National"

[[sources]]
id = "mint"
name = "Mint"
short = "ML"
tone = 2
homepage = "https://www.livemint.com/"
feed = "https://www.livemint.com/feed"
category = "Business"
"""

SOURCE_NAMES = {"the-hindu": "The Hindu", "indian-express": "Indian Express", "mint": "Mint"}
SOURCE_TONES = {"the-hindu": 0, "indian-express": 1, "mint": 2}

# Every environment variable that Settings.load() reads. Cleared for each test so
# developer machines and CI behave the same way.
ENV_KEYS = (
    "LLM_API_KEY",
    "NVIDIA_API_KEY",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_STORIES_PER_RUN",
    "LLM_MAX_STORIES_PER_DAY",
    "LLM_MAX_OUTPUT_TOKENS",
    "LLM_MAX_ATTEMPTS",
    "LLM_TEMPERATURE",
    "LLM_TOP_P",
    "LLM_EXTRA_BODY",
    "LLM_REASONING_EFFORT",
    "SPLITLINE_DISABLE_LLM",
    "SPLITLINE_ROOT",
    "SPLITLINE_USER_AGENT",
    "SITE_URL",
    "CONTACT_EMAIL",
    "RETENTION_DAYS",
    "MAX_STORY_AGE_HOURS",
    "CLUSTER_WINDOW_HOURS",
    "MAX_ARTICLES_PER_STORY",
    "MAX_STORIES_PER_EDITION",
    "MIN_SOURCES_PER_STORY",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "sources.toml").write_text(SOURCES_TOML.strip() + "\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def settings(project: Path) -> Settings:
    return Settings.load(root=project)


@pytest.fixture
def make_article():
    counter = itertools.count(1)

    def _make(
        source_id: str = "the-hindu",
        title: str = "A headline",
        excerpt: str = "",
        *,
        url: str | None = None,
        published_at: str = "2026-12-30T10:00:00Z",
        source_name: str | None = None,
        tone: int | None = None,
        wire_copy: bool = False,
        category: str = "National",
    ) -> Article:
        number = next(counter)
        return Article(
            source_id=source_id,
            source_name=source_name or SOURCE_NAMES.get(source_id, source_id.title()),
            title=title,
            url=url or f"https://example.test/{source_id}/{number}",
            excerpt=excerpt,
            published_at=published_at,
            category=category,
            language="en",
            wire_copy=wire_copy,
            tone=SOURCE_TONES.get(source_id, 0) if tone is None else tone,
        )

    return _make
