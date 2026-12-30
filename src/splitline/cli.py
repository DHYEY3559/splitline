"""Command line entry point for Splitline."""

from __future__ import annotations

import argparse
import functools
import sys
import time
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from .config import Settings
from .feeds import fetch_all
from .models import parse_dt
from .pipeline import PipelineError, load_editions, refresh

TRIAL_NOTICE = (
    "Note: NVIDIA's hosted NIM endpoint (integrate.api.nvidia.com) is a free trial service. "
    "NVIDIA's API Trial Terms limit it to non-production use and say prompts and outputs may be "
    "logged to improve NVIDIA products. For a public launch, point LLM_BASE_URL / LLM_API_KEY / "
    "LLM_MODEL at a production provider - no code changes needed."
)


def _load_settings(args: argparse.Namespace) -> Settings:
    return Settings.load(root=args.root, sources_path=args.sources)


def _parse_now(raw: str | None) -> datetime | None:
    if not raw:
        return None
    return parse_dt(raw)


def cmd_run(args: argparse.Namespace) -> int:
    settings = _load_settings(args)
    use_llm = not args.no_llm
    if use_llm and settings.llm.enabled and "integrate.api.nvidia.com" in settings.llm.base_url:
        print(TRIAL_NOTICE)
        print()
    try:
        result = refresh(
            settings,
            now=_parse_now(args.now),
            use_llm=use_llm,
            render=not args.no_render,
            log=print,
        )
    except PipelineError as exc:
        print(f"Refresh failed: {exc}", file=sys.stderr)
        return 1
    if result.warnings:
        print(f"{len(result.warnings)} warning(s):")
        for warning in result.warnings[:10]:
            print(f"  - {warning}")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    from .render import render_site

    settings = _load_settings(args)
    editions = load_editions(settings.editions_dir)
    if not editions:
        print(
            "No editions saved yet. Run `python -m splitline run` first (without a key it still builds "
            "the extractive, headlines-only site).",
            file=sys.stderr,
        )
        return 1
    now = _parse_now(args.now) or datetime.now(timezone.utc)
    written = render_site(settings, editions, now=now)
    print(f"Rendered {len(written)} files from {len(editions)} edition(s) into {settings.public_dir}.")
    return 0


def cmd_check_sources(args: argparse.Namespace) -> int:
    settings = _load_settings(args)
    print(f"Checking {len(settings.sources)} feeds...")
    started = time.monotonic()
    results = fetch_all(settings.sources, settings.user_agent, timeout=20.0)
    failed = 0
    for result in results:
        if result.ok:
            latest = result.articles[0].published_at if result.articles else "-"
            print(f"  OK    {result.source.name:<24} {len(result.articles):>2} entries, latest {latest}")
        else:
            failed += 1
            print(f"  FAIL  {result.source.name:<24} {result.error}")
    elapsed = time.monotonic() - started
    print(f"{len(results) - failed}/{len(results)} feeds OK in {elapsed:.1f}s.")
    return 1 if failed else 0


def cmd_serve(args: argparse.Namespace) -> int:
    settings = _load_settings(args)
    if not (settings.public_dir / "index.html").is_file():
        print("public/index.html does not exist yet. Run `python -m splitline run` or `build` first.", file=sys.stderr)
        return 1
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(settings.public_dir))
    try:
        server = ThreadingHTTPServer((args.bind, args.port), handler)
    except OSError as exc:
        print(f"Could not start preview server on {args.bind}:{args.port}: {exc}", file=sys.stderr)
        return 1
    print(f"Previewing {settings.public_dir} at http://{args.bind}:{args.port}/ (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="splitline",
        description="Splitline: compare how Indian news outlets frame the same story.",
    )
    parser.add_argument("--root", default=None, help="Project root (default: current directory)")
    parser.add_argument("--sources", default=None, help="Path to sources.toml (default: <root>/config/sources.toml)")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="Fetch feeds, build an edition and render the static site")
    run_parser.add_argument("--no-llm", action="store_true", help="Skip AI analysis; use original headlines only")
    run_parser.add_argument("--no-render", action="store_true", help="Save the edition without rendering HTML")
    run_parser.add_argument("--now", default=None, help="Override current time (ISO-8601; for testing)")
    run_parser.set_defaults(func=cmd_run)

    build_parser_ = sub.add_parser("build", help="Re-render public/ from saved editions without fetching")
    build_parser_.add_argument("--now", default=None, help="Override current time (ISO-8601; for testing)")
    build_parser_.set_defaults(func=cmd_build)

    check_parser = sub.add_parser("check-sources", help="Fetch every feed in the registry and report status")
    check_parser.set_defaults(func=cmd_check_sources)

    serve_parser = sub.add_parser("serve", help="Preview public/ on a local HTTP server")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--bind", default="127.0.0.1")
    serve_parser.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
