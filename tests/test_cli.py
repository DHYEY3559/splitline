from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from splitline.analysis import extractive_analysis
from splitline.cli import build_parser, main
from splitline.feeds import FetchResult
from splitline.models import Article, Edition, Story


def save_edition(project) -> str:
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    articles = [
        Article(
            source_id="the-hindu",
            source_name="The Hindu",
            title="Tamil Nadu moves Supreme Court against Madras HC verdict on quota",
            url="https://www.thehindu.com/news/story-one.ece",
            excerpt="The state appealed the verdict.",
            published_at="2026-12-30T10:00:00Z",
        ),
        Article(
            source_id="indian-express",
            source_name="Indian Express",
            title="Tamil Nadu moves SC against Madras HC order on quota",
            url="https://indianexpress.com/article/story-two/",
            excerpt="The appeal challenges the order.",
            published_at="2026-12-30T09:30:00Z",
        ),
    ]
    story = Story(
        slug="tamil-nadu-moves-court-00000000",
        edition="2026-12-30-1730",
        analysis=extractive_analysis(articles, generated_at="2026-12-30T12:00:00Z"),
        articles=articles,
        created_at="2026-12-30T12:00:00Z",
    )
    edition = Edition(
        id="2026-12-30-1730",
        generated_at="2026-12-30T12:00:00Z",
        generated_at_ist="2026-12-30T17:30+05:30",
        stories=[story],
        run={},
    )
    editions_dir = project / "content" / "editions"
    editions_dir.mkdir(parents=True)
    (editions_dir / "2026-12-30-1730.json").write_text(json.dumps(edition.to_dict()), encoding="utf-8")
    return story.slug


def test_parser_exposes_expected_commands():
    parser = build_parser()
    for command in ("run", "build", "check-sources", "serve"):
        assert parser.parse_args([command]).command == command


def test_build_renders_saved_editions(project, capsys):
    slug = save_edition(project)

    code = main(["--root", str(project), "build"])

    assert code == 0
    out = capsys.readouterr().out
    assert "Rendered" in out and "1 edition" in out
    assert (project / "public" / "index.html").is_file()
    assert (project / "public" / "stories" / slug / "index.html").is_file()


def test_build_without_editions_fails_helpfully(project, capsys):
    assert main(["--root", str(project), "build"]) == 1
    err = capsys.readouterr().err
    assert "No editions saved yet" in err


def test_missing_source_registry_is_a_configuration_error(tmp_path, capsys):
    assert main(["--root", str(tmp_path / "missing"), "build"]) == 2
    assert "Configuration error" in capsys.readouterr().err


def test_run_passes_flags_and_prints_trial_notice(project, monkeypatch, capsys):
    captured: dict = {}

    def fake_refresh(settings, *, now=None, use_llm=None, render=True, log=print):
        captured.update({"now": now, "use_llm": use_llm, "render": render, "model": settings.llm.model})
        return SimpleNamespace(warnings=["one warning"])

    monkeypatch.setattr("splitline.cli.refresh", fake_refresh)
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")

    code = main(["--root", str(project), "run", "--no-render", "--now", "2026-12-30T12:00:00Z"])

    assert code == 0
    assert captured["use_llm"] is True
    assert captured["render"] is False
    assert captured["now"] == datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    out = capsys.readouterr().out
    assert "trial service" in out
    assert "1 warning(s)" in out and "one warning" in out


def test_run_with_no_llm_skips_trial_notice(project, monkeypatch, capsys):
    captured: dict = {}

    def fake_refresh(settings, *, now=None, use_llm=None, render=True, log=print):
        captured["use_llm"] = use_llm
        return SimpleNamespace(warnings=[])

    monkeypatch.setattr("splitline.cli.refresh", fake_refresh)
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")

    assert main(["--root", str(project), "run", "--no-llm"]) == 0
    assert captured["use_llm"] is False
    assert "trial service" not in capsys.readouterr().out


def test_run_reports_pipeline_errors(project, monkeypatch, capsys):
    from splitline.pipeline import PipelineError

    def failing_refresh(*args, **kwargs):
        raise PipelineError("Every feed failed")

    monkeypatch.setattr("splitline.cli.refresh", failing_refresh)

    assert main(["--root", str(project), "run", "--no-llm"]) == 1
    assert "Every feed failed" in capsys.readouterr().err


def test_run_rejects_bad_now(project, monkeypatch, capsys):
    monkeypatch.setattr("splitline.cli.refresh", lambda *args, **kwargs: pytest.fail("refresh must not run"))
    assert main(["--root", str(project), "run", "--now", "yesterday"]) == 2
    assert "Configuration error" in capsys.readouterr().err


def test_check_sources_reports_failures(settings, monkeypatch, capsys):
    results = [
        FetchResult(source=settings.sources[0], articles=[], ok=True),
        FetchResult(source=settings.sources[1], ok=False, error="HTTP 503"),
    ]
    monkeypatch.setattr("splitline.cli.fetch_all", lambda *args, **kwargs: results)

    assert main(["--root", str(settings.root), "check-sources"]) == 1
    out = capsys.readouterr().out
    assert "OK    The Hindu" in out
    assert "FAIL  Indian Express" in out and "HTTP 503" in out
    assert "1/2 feeds OK" in out


def test_check_sources_exits_zero_when_all_ok(settings, monkeypatch, capsys):
    results = [FetchResult(source=source, articles=[], ok=True) for source in settings.sources]
    monkeypatch.setattr("splitline.cli.fetch_all", lambda *args, **kwargs: results)

    assert main(["--root", str(settings.root), "check-sources"]) == 0
    assert "3/3 feeds OK" in capsys.readouterr().out


def test_serve_without_build_fails_helpfully(project, capsys):
    assert main(["--root", str(project), "serve"]) == 1
    assert "public/index.html does not exist" in capsys.readouterr().err
