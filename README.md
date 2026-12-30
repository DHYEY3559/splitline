# Splitline

**The same story, as India's newsrooms tell it.**

Splitline reads the public RSS feeds of Indian news outlets, groups reports on the same event, and publishes a static page showing how each outlet frames it — a neutral comparison headline, framing panels with the outlet's own words, shared facts, and a link to every original report.

- **Live site:** `public/` — plain HTML and CSS, no client-side JavaScript, no login, no trackers.
- **Zero hosting cost:** Vercel Hobby serves the static files, GitHub Actions refreshes them three times a day, and content lives in a private GitHub repo. No database, no server, no paid services.
- **AI:** any OpenAI-compatible chat API. The default is the free NVIDIA NIM trial endpoint (read the caveat below); moving to Vercel AI Gateway or another provider is an environment-variable change only.

> **Trial-key caveat.** NVIDIA's hosted NIM endpoint (`integrate.api.nvidia.com`) is a free trial. NVIDIA's API Trial Terms limit it to trial / non-production use and state that prompts and outputs may be logged to improve NVIDIA products. That is fine for trying Splitline out, but before a public launch point the LLM settings at a production provider (see [Switching to Vercel AI Gateway](#switching-to-vercel-ai-gateway)). Prompts contain only RSS headlines, short excerpts, outlet names and timestamps — no reader data.

---

## How one refresh works

1. **Fetch** — polls every feed in `config/sources.toml` in a small thread pool and keeps titles, links, publication times and short RSS excerpts. No article pages are scraped, no paywall is bypassed.
2. **Filter** — drops entries older than `MAX_STORY_AGE_HOURS` (48h) or dated more than 6 hours in the future.
3. **Cluster** — greedy, time-bounded clustering on headline + excerpt TF-IDF similarity, headline word overlap and shared proper nouns. At least two outlets must cover the same event within `CLUSTER_WINDOW_HOURS` (36h), with one article per outlet. Near-identical reports are flagged as syndicated copy; a story needs at least two *non-syndicated* outlets or it is dropped.
4. **Analyse** — for each story, a cached, validated LLM result is reused if present. Otherwise, while the per-run and per-day budgets allow, the LLM drafts a neutral headline, split line, shared facts and 2–4 framing panels. If the call fails or any validation rule fails, the story falls back to a plain, headline-only layout.
5. **Save** — writes `content/editions/{YYYY-MM-DD-HHMM}.json` (IST edition id), prunes editions older than `RETENTION_DAYS` (14), and saves the validated analysis cache in `content/cache/llm.json`.
6. **Render** — rebuilds `public/` from scratch with Jinja2: home, story pages, edition pages, archive, about, 404, `robots.txt`, and — only when `SITE_URL` is set — `sitemap.xml` and `feed.xml`.

### What the LLM may and may not do

The model is treated as an untrusted copywriter. Before anything reaches a page:

- every panel **quote** must be a verbatim substring (ignoring case, spacing and curly-quote style) of that outlet's own RSS title or excerpt; the original slice is restored;
- every **panel** must name a distinct outlet that actually carries independent copy in that story;
- every **shared fact** must cite at least two outlets that exist in the story;
- the comparison **headline** may not copy an outlet's headline;
- only validated results are cached. A failed check costs nothing: the story is shown as "Headlines only" with the original headlines side by side.

Original headlines are never rewritten. Panels are labelled as AI-written, and every publisher link carries `target="_blank"` and `rel="noopener noreferrer nofollow"`.

---

## Local quick start

Requirements: Python 3.12.

```powershell
cd splitline
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# Optional: try the AI path locally
Copy-Item .env.example .env
#   open .env and set NVIDIA_API_KEY=...   (never commit .env)

.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m splitline check-sources
.\.venv\Scripts\python.exe -m splitline run          # or: run --no-llm
.\.venv\Scripts\python.exe -m splitline serve        # http://127.0.0.1:8000/
```

Without a key (or with `--no-llm`) the site still builds completely, using the extractive, headlines-only layout. That is also the fastest way to test clustering locally:

```powershell
.\.venv\Scripts\python.exe -m splitline run --no-llm
```

On macOS/Linux use `python3 -m venv .venv`, `.venv/bin/python`, and `cp .env.example .env`.

### Commands

| Command | What it does |
| --- | --- |
| `python -m splitline run` | Fetch feeds, build one edition, render `public/`. Uses the LLM if a key is configured. |
| `python -m splitline run --no-llm` | Same, but never calls an LLM (zero API usage). |
| `python -m splitline run --no-render` | Save the edition and cache without touching `public/`. |
| `python -m splitline build` | Re-render `public/` from saved editions without fetching. |
| `python -m splitline check-sources` | Fetch every feed and print OK/FAIL; exits non-zero if any feed fails. |
| `python -m splitline serve [--port 8000]` | Preview `public/` with a local HTTP server. |

Global flags: `--root <dir>` (project root, default current directory) and `--sources <path>` (alternate `sources.toml`).

`run --now 2026-12-30T12:00:00Z`, `run --no-llm`, and `build --now ...` are handy for testing time-dependent behaviour.

### Environment variables

Settings load from real environment variables first, then from `.env` in the project root. `NVIDIA_API_KEY` and `LLM_API_KEY` are never written to disk by Splitline; keep them out of git.

| Variable | Default | Purpose |
| --- | --- | --- |
| `NVIDIA_API_KEY` | — | Trial key from [build.nvidia.com](https://build.nvidia.com). Enables AI when present. |
| `LLM_API_KEY` | — | Generic provider key; takes precedence over `NVIDIA_API_KEY`. Use this for Vercel AI Gateway or any other provider. |
| `LLM_BASE_URL` | `https://integrate.api.nvidia.com/v1` | OpenAI-compatible base URL (the code appends `/chat/completions`). |
| `LLM_MODEL` | `openai/gpt-oss-20b` | Model id sent to the provider. |
| `LLM_MAX_STORIES_PER_RUN` | `4` | Maximum new LLM analyses per refresh. Cached stories and extractive fallbacks do not count. |
| `LLM_MAX_STORIES_PER_DAY` | `12` | Maximum successful LLM analyses per IST calendar day (counted from cache entries). |
| `LLM_TIMEOUT_SECONDS` | `120` | Per-attempt HTTP timeout (minimum 10). |
| `LLM_MAX_ATTEMPTS` | `3` | Attempts on timeouts, network errors, HTTP 408/409/425/429/5xx (1–5). |
| `LLM_TEMPERATURE` / `LLM_TOP_P` | `0.6` / `0.95` | Sampling settings. |
| `LLM_MAX_OUTPUT_TOKENS` | `3000` | `max_tokens` (minimum 512). |
| `LLM_REASONING_EFFORT` | — | Optional `reasoning_effort` field for reasoning models (e.g. `low`). |
| `LLM_EXTRA_BODY` | — | JSON object merged into the request body for provider-specific switches. |
| `SPLITLINE_DISABLE_LLM` | — | Set to `true` to force headlines-only mode even if a key exists. |
| `SITE_URL` | — | Public origin, e.g. `https://splitline.vercel.app`. Enables canonical URLs, Open Graph URLs, `sitemap.xml`, `feed.xml` and the robots sitemap line. |
| `CONTACT_EMAIL` | — | Optional contact address shown in the footer and About page (overrides `sources.toml`). |
| `SPLITLINE_USER_AGENT` | `SplitlineBot/0.1 (...)` | User agent sent to feeds. Set something with a real contact URL before heavy use. |
| `RETENTION_DAYS` | `14` | Editions, story pages and cache entries older than this are pruned. |
| `MAX_STORY_AGE_HOURS` | `48` | Ignore articles older than this. |
| `CLUSTER_WINDOW_HOURS` | `36` | Maximum age gap between two reports in the same story. |
| `MAX_ARTICLES_PER_STORY` | `8` | Cap on outlets shown per story. |
| `MAX_STORIES_PER_EDITION` | `12` | Cap on stories published per refresh. |
| `MIN_SOURCES_PER_STORY` | `2` | Independent outlets required to publish a comparison (minimum 2). |

The trial key is meant to be used sparingly: three runs per day with at most 4 new analyses per run and 12 per day stays far inside NIM's request limits. Stories served from cache or rendered extractively make no API calls.

---

## Switching to Vercel AI Gateway

The LLM client only speaks the OpenAI-compatible `/chat/completions` shape, so switching providers means changing environment variables — no code changes.

**.env (local):**

```dotenv
# NVIDIA_API_KEY=...            # remove or leave unset
LLM_API_KEY=your_vercel_ai_gateway_key
LLM_BASE_URL=https://ai-gateway.vercel.sh/v1
LLM_MODEL=nvidia/nemotron-nano-9b-v2
```

`openai/gpt-oss-20b` is also available on the gateway if you prefer to keep the same model. Gateway pricing, included credit and model availability are whatever Vercel currently lists; check your usage there. Once `LLM_BASE_URL` / `LLM_MODEL` change, cache keys change with the model name, so the first run after switching analyses stories fresh.

**GitHub Actions:**

- Secret `LLM_API_KEY` — your gateway key.
- Variables `LLM_BASE_URL` and `LLM_MODEL` — values above.
- You can delete the `NVIDIA_API_KEY` secret afterwards.

The same approach works for any OpenAI-compatible endpoint (OpenRouter, Together, Groq, local Ollama at `http://localhost:11434/v1`, etc.).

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

### 2. Repository secrets and variables

In the GitHub repo: **Settings → Secrets and variables → Actions**.

- **Secret** `NVIDIA_API_KEY` — your NIM trial key. (Or `LLM_API_KEY` + the two variables below.)
- **Variable** `SITE_URL` — `https://<your-project>.vercel.app` with no trailing slash. Add it after Vercel gives you the domain, then run the workflow once so canonical links and the sitemap are baked in.
- Optional variable `CONTACT_EMAIL` and `SPLITLINE_USER_AGENT`.
- Optional workflow files: set `repository_url` under `[site]` in `config/sources.toml` if you want a "Source code" footer link.

The workflow (`.github/workflows/refresh.yml`) runs on `0 3,11,19 * * *` UTC (08:30, 16:30 and 00:30 IST) and can be started by hand via **Actions → Refresh editions → Run workflow** (tick "Skip AI analysis" for a zero-call run). It installs dependencies, runs the tests, runs `python -m splitline run`, and commits `content/` and `public/` back to the branch if anything changed. GitHub Actions minutes for a private repo on the free plan (2,000/month) are far more than three short runs a day need.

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

To add an outlet: append a `[[sources]]` block, run `python -m splitline check-sources`, then `python -m splitline run --no-llm` to see whether it clusters sensibly. Clustering thresholds (`DEFAULT_THRESHOLD` in `src/splitline/cluster.py`) were tuned on live feeds in December 2026; revisit them if coverage shifts.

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
│   ├── analysis.py              # prompt, JSON validation, quote checks, fallback, cache
│   ├── cli.py / __main__.py     # run, build, check-sources, serve
│   ├── cluster.py               # clustering + syndicated-copy detection
│   ├── config.py                # settings, env, sources.toml
│   ├── feeds.py                 # RSS fetch + clean article records
│   ├── llm.py                   # OpenAI-compatible client with bounded retries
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
- AI analysis is labelled on the home page, story pages and About page; original headlines are shown unmodified and link to the publisher.
- No reader data is collected: no cookies, analytics, ads, fonts or third-party requests.

---

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The suite is offline: feeds, HTTP responses and LLM replies are mocked. It covers text helpers, RSS parsing, clustering and syndicated-copy rules, quote matching and every validation rejection, the extractive fallback, cache/IST-day budgeting, LLM retries, the full pipeline (extractive, AI, cached, budget-capped, fallback, all-feeds-failed), the renderer (output files, escaping, CSP-safe HTML, internal link crawl, sitemap/Atom) and the CLI.

## Known limitations

- **Clustering is heuristic.** It works on headlines and excerpts, so it misses some shared stories and can pair two similar-sounding but different events (for example, a roundup column that mentions another outlet's scoop). Raise `DEFAULT_THRESHOLD` in `src/splitline/cluster.py` for precision, lower it for recall, and always spot-check a live run.
- **RSS excerpts vary.** Some feeds supply one sentence, some supply most of the article. The analysis can only be as good as the supplied text.
- **AI summaries can be wrong** even when every quote is verified; panels describe emphasis, not truth.
- **GitHub Actions schedules can run late** under load, so edition times drift by a few minutes (sometimes more). Use `workflow_dispatch` if you need an immediate refresh.
- **Trial endpoint.** The default NVIDIA NIM key is for prototyping only per NVIDIA's trial terms. The prototype also has no automated content moderation beyond the structural checks above; review the site before sharing it widely.
- **No licence file** is included yet; add one before making the code public.

Headlines, excerpts and quotes belong to their respective publishers. Splitline links to every original report and claims no ownership over that content.
