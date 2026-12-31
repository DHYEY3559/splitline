# Splitline

**The same story, as India's newsrooms tell it.**

Splitline reads the public RSS feeds of Indian news outlets, groups reports on the same event, and publishes a static page showing how each outlet frames it — a neutral comparison headline, framing panels with the outlet's own words, shared facts, and a link to every original report.

- **Live site:** `public/` — plain HTML and CSS, no client-side JavaScript, no login, no trackers.
- **Zero hosting cost:** Vercel Hobby serves the static files, GitHub Actions refreshes them four times a day, and content lives in a private GitHub repo. No database, no server, no paid services, no API key required.
- **Deterministic by default:** comparison lines are generated from RSS text using rule-based framing. No language model, no API key, no network at build time. Runs on any host with 200-300 MB of RAM.

---

## How one refresh works

1. **Fetch** — polls every feed in `config/sources.toml` in a small thread pool and keeps titles, links, publication times and short RSS excerpts. No article pages are scraped, no paywall is bypassed.
2. **Filter** — drops entries older than `MAX_STORY_AGE_HOURS` (48h) or dated more than 6 hours in the future.
3. **Cluster** — greedy, time-bounded clustering on headline + excerpt TF-IDF similarity, headline word overlap and shared proper nouns. At least two outlets must cover the same event within `CLUSTER_WINDOW_HOURS` (36h), with one article per outlet. Near-identical reports are flagged as syndicated copy; a story needs at least two *non-syndicated* outlets or it is dropped.
4. **Analyse** — deterministic rules build a neutral headline from shared keywords, a one-line comparison between outlets using internal framing angles (community, legal, policy, economic, human — never shown as political labels), verbatim quotes from each outlet's own text, and shared facts grounded in entities that appear in at least two outlets.
5. **Save** — writes `content/editions/{YYYY-MM-DD-HHMM}.json` (IST edition id) and prunes editions older than `RETENTION_DAYS` (14).
6. **Render** — rebuilds `public/` from scratch with Jinja2: home, story pages, edition pages, archive, about, 404, `robots.txt`, and — only when `SITE_URL` is set — `sitemap.xml` and `feed.xml`.

### What the comparison does and does not do

Every line reaching a page is checked:

- every panel **quote** is a verbatim substring of that outlet's own RSS title or excerpt; the original slice is restored;
- every **panel** names a distinct outlet that actually carries independent copy in that story;
- every **shared fact** cites at least two outlets that exist in the story;
- the comparison **headline** may not copy an outlet's headline;
- original headlines are never rewritten, truncated or replaced. They are shown as published and link to the publisher.

The comparison never labels an outlet as left-wing, right-wing, or any political side. Framing angles are internal only; readers see outlet names and emphasis, never ideology tags.

---

## Local quick start

Requirements: Python 3.12.

```powershell
cd splitline
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

\.venv\Scripts\python.exe -m pytest
\.venv\Scripts\python.exe -m splitline check-sources
\.venv\Scripts\python.exe -m splitline run
\.venv\Scripts\python.exe -m splitline serve        # http://127.0.0.1:8000/
```

No API key, no `.env`, no model download is needed. The site builds completely offline.

On macOS/Linux use `python3 -m venv .venv`, `.venv/bin/python`, and `cp .env.example .env`.

### Commands

| Command | What it does |
| --- | --- |
| `python -m splitline run` | Fetch feeds, build one edition, render `public/`. |
| `python -m splitline run --no-render` | Save the edition without rendering HTML. |
| `python -m splitline build` | Re-render `public/` from saved editions without fetching. |
| `python -m splitline check-sources` | Fetch every feed and print OK/FAIL; exits non-zero if any feed fails. |
| `python -m splitline serve [--port 8000]` | Preview `public/` with a local HTTP server. |

Global flags: `--root <dir>` (project root, default current directory) and `--sources <path>` (alternate `sources.toml`).

`run --now 2026-12-30T12:00:00Z` and `build --now ...` are handy for testing time-dependent behaviour.

### Environment variables

Settings load from real environment variables first, then from `.env` in the project root. No secrets are required.

| Variable | Default | Purpose |
| --- | --- | --- |
| `SITE_URL` | — | Public origin, e.g. `https://splitline.vercel.app`. Enables canonical URLs, Open Graph URLs, `sitemap.xml`, `feed.xml` and the robots sitemap line. |
| `CONTACT_EMAIL` | — | Optional contact address shown in the footer and About page (overrides `sources.toml`). |
| `SPLITLINE_USER_AGENT` | `SplitlineBot/0.1 (...)` | User agent sent to feeds. Set something with a real contact URL before heavy use. |
| `RETENTION_DAYS` | `14` | Editions, story pages and cache entries older than this are pruned. |
| `MAX_STORY_AGE_HOURS` | `48` | Ignore articles older than this. |
| `CLUSTER_WINDOW_HOURS` | `36` | Maximum age gap between two reports in the same story. |
| `MAX_ARTICLES_PER_STORY` | `8` | Cap on outlets shown per story. |
| `MAX_STORIES_PER_EDITION` | `12` | Cap on stories published per refresh. |
| `MIN_SOURCES_PER_STORY` | `2` | Independent outlets required to publish a comparison (minimum 2). |

---

## Deploying for free

### 1. Private GitHub repository

```powershell
git init -b main
git add .
git commit -m "Initial Splitline build"
git remote add origin https://github.com/<you>/splitline.git
git push -u origin main
```

Make the repository **private** so `content/` (raw RSS excerpts and the analysis cache) stays out of public view. `public/` is the only thing Vercel serves.

### 2. Repository variables

In the GitHub repo: **Settings → Secrets and variables → Actions**.

- **Variable** `SITE_URL` — `https://<your-project>.vercel.app` with no trailing slash. Add it after Vercel gives you the domain, then run the workflow once so canonical links and the sitemap are baked in.
- Optional variable `CONTACT_EMAIL` and `SPLITLINE_USER_AGENT`.
- Optional workflow files: set `repository_url` under `[site]` in `config/sources.toml` if you want a "Source code" footer link.

The workflow (`.github/workflows/refresh.yml`) runs on `30 0,5,9,14 * * *` UTC (06:00, 11:00, 15:00 and 20:00 IST — morning drop, big afternoon/evening drop with a 15:00 refresh, night drop) and can be started by hand via **Actions → Refresh editions → Run workflow**. It installs dependencies, runs the tests, runs `python -m splitline run`, and commits `content/` and `public/` back to the branch if anything changed. GitHub Actions minutes for a private repo on the free plan (2,000/month) are far more than four short runs a day need.

### 3. Vercel Hobby

1. In Vercel: **Add New → Project → Import Git Repository** and pick the private repo (grant Vercel access to it).
2. Framework preset: **Other**. Leave the build command empty and the output directory at `public` (already declared in `vercel.json`). No environment variables are needed in Vercel — Vercel only hosts the files; GitHub Actions does the building.
3. Deploy. Every commit from the refresh workflow triggers a new production deployment automatically.
4. Copy the production URL into the `SITE_URL` GitHub variable and run the workflow once manually.

`vercel.json` also adds a strict Content-Security-Policy (`script-src 'none'`, `style-src 'self'`, no external requests), `X-Frame-Options: DENY`, `nosniff`, a referrer policy and a permissions policy. `public/404.html` is picked up as the 404 page.

**Do not** point Vercel's output directory at the repo root or add `content/` to `public/`: the RSS text and cache must stay private.

---

## Sources

`config/sources.toml` holds the outlet registry. Each entry needs `id`, `name`, `feed`, `homepage`, `category`, plus optional `short` (the 2–4 character mark shown on cards) and `tone` (colour slot 0–5).

Feeds are only added after `python -m splitline check-sources` confirms they are readable as plain RSS by a server. Some major Indian outlets block non-browser clients, return HTML bot-challenge pages, or have stale feeds; these are listed at the bottom of `config/sources.toml` with the reason and are intentionally not polled. **Do not try to bypass bot protection, paywalls or login walls** — if an outlet does not offer open RSS, leave it out.

To add an outlet: append a `[[sources]]` block, run `python -m splitline check-sources`, then `python -m splitline run` to see whether it clusters sensibly. Clustering thresholds (`DEFAULT_THRESHOLD` in `src/splitline/cluster.py`) were tuned on live feeds in December 2026; revisit them if coverage shifts.

---

## Project layout

```
splitline/
├── .env.example                 # env template (copy to .env, never commit .env)
├── .github/workflows/refresh.yml
├── config/sources.toml          # outlet registry + site metadata
├── content/                     # committed by the workflow, never served
│   ├── cache/llm.json           # validated analyses only
│   └── editions/*.json          # edition snapshots (pruned after RETENTION_DAYS)
├── public/                      # the whole deployed site (generated)
├── src/splitline/
│   ├── analysis.py              # deterministic framing analysis + validation + cache
│   ├── cli.py / __main__.py     # run, build, check-sources, serve
│   ├── cluster.py               # clustering + syndicated-copy detection
│   ├── config.py                # settings, env, sources.toml
│   ├── feeds.py                 # RSS fetch + clean article records
│   ├── llm.py                   # OpenAI-compatible client (kept for optional future LLM use)
│   ├── models.py                # Article / Story / Edition
│   ├── pipeline.py              # one refresh end to end
│   ├── render.py                # view models + static site writer
│   ├── templates/               # base, home, story, edition, archive, about, 404
│   └── static/                  # site.css, favicon.svg
├── tests/                       # pytest suite (no network needed)
├── pyproject.toml
└── vercel.json                  # outputDirectory: public, trailingSlash, security headers
```

### Design notes

- **No client JavaScript.** Every page is static HTML + one stylesheet, so the CSP can forbid scripts entirely and there is no public AI endpoint to abuse. Templates contain no inline `style=` or event handlers.
- **Brand.** Warm newsprint paper, ink text, one vermilion accent, Palatino-style serif display type, and a six-tone colour system where each outlet gets a stable swatch (also used on the segmented "split bar").
- **Rendering is atomic-ish.** `render_site()` builds into `.public-tmp/`, then swaps it in for `public/`, so a crash never leaves a half-updated site.

### Editorial rules baked into the code

- RSS titles and short excerpts only; no full-article or image republishing; no scraping of article pages.
- One report per outlet per story; later near-identical copies are marked syndicated and excluded from framing panels and independence counts.
- A comparison needs at least two independent outlets; all-syndicated clusters are dropped.
- No reader data is collected: no cookies, analytics, ads, fonts or third-party requests.

---

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The suite is offline: feeds and HTTP responses are mocked. It covers text helpers, RSS parsing, clustering and syndicated-copy rules, quote matching and every validation rejection, deterministic framing analysis, the full pipeline (cached, deterministic, all-feeds-failed), the renderer (output files, escaping, CSP-safe HTML, internal link crawl, sitemap/Atom) and the CLI.

## Known limitations

- **Clustering is heuristic.** It works on headlines and excerpts, so it misses some shared stories and can pair two similar-sounding but different events (for example, a roundup column that mentions another outlet's scoop). Raise `DEFAULT_THRESHOLD` in `src/splitline/cluster.py` for precision, lower it for recall, and always spot-check a live run.
- **RSS excerpts vary.** Some feeds supply one sentence, some supply most of the article. The analysis can only be as good as the supplied text.
- **Deterministic lines can be mechanical.** They follow templates you control, so they won't surprise you — but they also won't match the fluid variety of a language model. If you want LLM-generated lines later, the `llm.py` client is still in the codebase and can be wired back in with an API key.
- **GitHub Actions schedules can run late** under load, so edition times drift by a few minutes (sometimes more). Use `workflow_dispatch` if you need an immediate refresh.
- **No licence file** is included yet; add one before making the code public.

Headlines, excerpts and quotes belong to their respective publishers. Splitline links to every original report and claims no ownership over that content.
