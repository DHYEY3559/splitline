"""Small, dependency-free text helpers shared by ingestion, clustering and UI."""

from __future__ import annotations

import hashlib
import re
from html import unescape
from html.parser import HTMLParser
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9.&'-]{1,}(?:\s+[A-Z][A-Za-z0-9.&'-]{1,}){0,2}")

# Common English words plus the vocabulary every Indian news feed overuses.
# Removing them keeps similarity and framing signals focused on the story.
STOPWORDS = frozenset(
    """
    a about above across after afterwards again against all almost alone along already also although always am among amongst
    amount an and another any anyhow anyone anything anyway anywhere are around as at back be became because become becomes
    becoming been before beforehand behind being below beside besides between beyond both bottom but by ca can cannot cant co con
    could couldnt cry de describe detail did didnt do does doesnt doing done dont down due during each eg eight either eleven else
    elsewhere empty enough etc even ever every everyone everything everywhere except few fifteen fifty fill find fire first five for
    former formerly forty found four from front full further get give go had has hasnt have he hence her here hereafter hereby herein
    hereupon hers herself him himself his how however hundred i ie if in indeed interest into is it its itself keep last latter latterly
    least less ltd made many may me meanwhile might mill mine more moreover most mostly move much must my myself name namely neither
    never nevertheless next nine no nobody none noone nor not nothing now nowhere of off often on once one only onto or other others
    otherwise our ours ourselves out over own part per perhaps please put rather re same see seem seemed seeming seems serious several
    she should show side since sincere six sixty so some somehow someone something sometime sometimes somewhere still such system take ten
    than that the their them themselves then thence there thereafter thereby therefore therein thereupon these they thick thin third this
    those though three through throughout thru thus to together too top toward towards twelve twenty two un under until up upon us very
    via was we well were what whatever when whence whenever where whereafter whereas whereby wherein whereupon wherever whether which
    while whither who whoever whole whom whose why will with within without would yet you your yours yourself yourselves
    news update updates live latest breaking today now watch read video photos photo report reports reporting reported said says say
    told according reuters pti ani press trust india indian govt government centre center central minister ministry officials official
    new big top full year years day days time week weeks month months amid ahead after before over under than also just
    """.split()
)


class _TextExtractor(HTMLParser):
    """Strip markup, scripts and styles and keep readable text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript", "template", "svg"}:
            self._skip_depth += 1
        elif tag in {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "blockquote"} and not self._skip_depth:
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "template", "svg"} and self._skip_depth:
            self._skip_depth -= 1
        elif tag in {"p", "div", "li", "h1", "h2", "h3", "h4", "blockquote"} and not self._skip_depth:
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)


def normalize_space(text: str) -> str:
    return _WS_RE.sub(" ", text or "").strip()


def strip_html(raw: str | None) -> str:
    """Turn an RSS summary/content blob into plain text."""
    if not raw:
        return ""
    parser = _TextExtractor()
    try:
        parser.feed(raw)
        parser.close()
        text = "".join(parser.parts)
    except Exception:  # noqa: BLE001 - malformed feed markup should never break a run
        text = re.sub(r"<[^>]+>", " ", raw)
    return normalize_space(unescape(text))


def truncate(text: str, limit: int) -> str:
    text = normalize_space(text)
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:.-")
    if not cut:
        cut = text[:limit]
    return cut + "…"


def tokenize(text: str) -> list[str]:
    """Lowercase Unicode word tokens with stopwords removed."""
    tokens: list[str] = []
    for match in _WORD_RE.finditer((text or "").lower()):
        token = match.group(0)
        if len(token) < 3 or token in STOPWORDS or token.isdigit():
            continue
        tokens.append(token)
    return tokens


def title_tokens(title: str) -> set[str]:
    return set(tokenize(title))


def proper_nouns(text: str) -> set[str]:
    """Cheap entity proxy: capitalised words/phrases in English headlines."""
    found: set[str] = set()
    for match in _ENTITY_RE.finditer(text or ""):
        phrase = normalize_space(match.group(0)).strip(".-'\"“”")
        parts = [p for p in phrase.split() if p.lower() not in STOPWORDS]
        if not parts:
            continue
        # Keep the final word of a phrase too, so "Union Home Minister Amit Shah" yields the head noun.
        for part in (parts[0], parts[-1]):
            clean = part.lower().strip(".")
            if len(clean) >= 3:
                found.add(clean)
    return found


def slugify(text: str, max_len: int = 72) -> str:
    ascii_text = _WS_RE.sub("-", re.sub(r"[^a-z0-9]+", " ", (text or "").lower())).strip("-")
    if len(ascii_text) > max_len:
        ascii_text = ascii_text[:max_len].rsplit("-", 1)[0].strip("-")
    return ascii_text or "story"


def canonical_url(raw: str | None) -> str:
    """Normalise an article URL: no fragments, no tracking params, no default ports."""
    if not raw:
        return ""
    raw = raw.strip()
    try:
        parts = urlsplit(raw)
    except ValueError:
        return ""
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        return ""
    host = parts.netloc.lower()
    if parts.scheme == "http" and host.endswith(":80"):
        host = host[:-3]
    if parts.scheme == "https" and host.endswith(":443"):
        host = host[:-4]
    query_pairs = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_")
        and key.lower() not in {"fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid", "igshid", "ref"}
    ]
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    return urlunsplit((parts.scheme, host, path, urlencode(query_pairs, doseq=True), ""))


def normalize_title(title: str) -> str:
    return normalize_space(re.sub(r"\s+[\-|–—:]\s+[^\-|–—:]{2,40}$", "", title or "")).lower()


MARK_SLOTS = 6
_NAME_FILLER = {"the", "of", "and", "in", "on", "for", "a", "an"}


def mark_index(source_id: str) -> int:
    """Deterministic colour slot for a source mark (six muted editorial hues)."""
    digest = hashlib.md5(source_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % MARK_SLOTS


def short_name(name: str) -> str:
    """Compact label for source marks when the registry has no explicit one."""
    words = [word for word in re.split(r"[^A-Za-z0-9]+", name or "") if word]
    significant = [word for word in words if word.lower() not in _NAME_FILLER] or words
    if not significant:
        return "?"
    if len(significant) == 1:
        word = significant[0]
        return word.upper() if len(word) <= 4 else word[:3].upper()
    return "".join(word[0] for word in significant[:3]).upper()


def jaccard(left: set, right: set) -> float:
    if not left or not right:
        return 0.0
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def shingles(tokens: list[str], size: int = 3) -> set[tuple[str, ...]]:
    if len(tokens) < size:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


