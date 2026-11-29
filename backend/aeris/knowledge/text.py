"""Fetch openly licensed documents and turn them into clean, heading-aware chunks (ADR-0010)."""

from __future__ import annotations

import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote

from aeris.knowledge.schema import Chunk, Source

USER_AGENT = "AerisKnowledgeBuilder/0.1 (https://github.com/VicoAritonang/aeris-public; open-source data science agent)"
DROP_SECTIONS = {"see also", "references", "external links", "further reading", "notes", "bibliography",
                 "citations", "sources", "footnotes", "examples", "api reference"}
TARGET_WORDS = 420
MIN_WORDS = 40


# ------------------------------------------------------------------ fetching
def fetch(src: Source, cache_dir: Path | None = None, timeout: float = 45) -> str:
    """Download a source (cached by URL hash). Returns raw text (rst/md/html) or a Wikipedia plain-text extract."""
    key = hashlib.sha256(src.url.encode()).hexdigest()[:24]
    if cache_dir is not None:
        cp = cache_dir / f"{key}.txt"
        if cp.exists():
            return cp.read_text(encoding="utf-8")
    import httpx

    url = src.url
    if src.format == "wikipedia":
        title = unquote(src.url.rsplit("/wiki/", 1)[-1])
        url = ("https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&exsectionformat=wiki"
               f"&format=json&redirects=1&titles={quote(title)}")
    if src.format == "text" and not url.startswith("http"):
        text = Path(url).read_text(encoding="utf-8", errors="replace")
    else:
        r = httpx.get(url, follow_redirects=True, timeout=timeout, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        text = r.text
        if src.format == "wikipedia":
            pages = json.loads(text)["query"]["pages"]
            text = next(iter(pages.values())).get("extract", "")
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / f"{key}.txt").write_text(text, encoding="utf-8")
    return text


# ------------------------------------------------------------------ converters -> list[(heading_path, text)]
Section = tuple[str, str]
_RST_UNDERLINE = re.compile(r"^([=\-~^*+#\"'`])\1{2,}\s*$")
_RST_ROLE = re.compile(r":[\w:.-]+:`([^`<]*?)(?:\s*<[^>]*>)?`")
_RST_LINK = re.compile(r"`([^`<]+?)\s*<[^>]+>`_+")
_RST_SKIP_DIRECTIVES = ("code-block", "code", "plot", "figure", "image", "literalinclude", "testcode", "testoutput",
                        "doctest", "currentmodule", "autosummary", "toctree", "include", "raw", "only", "rubric",
                        "dropdown", "minigallery", "jupyter-execute", "ipython", "math", "list-table", "csv-table",
                        "table", "_", "|", "sourcecode", "contents", "highlight", "role", "default-role", "meta")


def _clean_inline(s: str) -> str:
    s = _RST_LINK.sub(r"\1", s)
    s = _RST_ROLE.sub(lambda m: m.group(1).strip().lstrip("~"), s)
    s = re.sub(r"``([^`]+)``", r"\1", s)
    s = re.sub(r"`([^`]+)`_*", r"\1", s)
    s = re.sub(r"\|(\w[\w -]*)\|", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)  # markdown links
    s = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", s)
    s = re.sub(r"\{%.*?%\}|\{\{.*?\}\}|\{#[\w-]+\}", "", s)  # catboost/yfm templating and anchors
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"\*\*([^*]+)\*\*|\*([^*]+)\*", lambda m: m.group(1) or m.group(2), s)
    return s


def rst_sections(raw: str) -> list[Section]:
    lines = raw.splitlines()
    out: list[Section] = []
    path: list[tuple[str, str]] = []  # (underline char, title)
    buf: list[str] = []
    skip_indent: int | None = None

    def flush() -> None:
        txt = _clean_inline("\n".join(buf)).strip()  # roles may span lines, so clean the joined text
        if txt:
            out.append((" > ".join(t for _, t in path), txt))
        buf.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if skip_indent is not None:
            if stripped and indent <= skip_indent:
                skip_indent = None
            else:
                i += 1
                continue
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if stripped and not _RST_UNDERLINE.match(stripped) and _RST_UNDERLINE.match(nxt.strip()) \
                and len(nxt.strip()) >= len(stripped) - 1 and indent == 0:
            flush()
            ch = nxt.strip()[0]
            levels = [c for c, _ in path]
            if ch in levels:
                path = path[: levels.index(ch)]
            path.append((ch, _clean_inline(stripped)))
            i += 2
            continue
        if _RST_UNDERLINE.match(stripped):  # overline
            i += 1
            continue
        m = re.match(r"^(\s*)\.\.\s+([\w|_-]+)(::)?", line)
        if m:
            name = m.group(2).split("::")[0]
            if m.group(3) is None or name in _RST_SKIP_DIRECTIVES or name.startswith("_"):
                skip_indent = len(m.group(1))
                i += 1
                continue
            # admonitions etc.: keep their body text
            rest = line.split("::", 1)[1].strip()
            if rest:
                buf.append(_clean_inline(rest))
            i += 1
            continue
        if stripped.startswith(">>>") or stripped.startswith("..."):
            i += 1
            continue
        if stripped.endswith("::") and not stripped.startswith(".."):
            buf.append(_clean_inline(stripped[:-1].rstrip(":") + ":"))
            skip_indent = indent
            i += 1
            continue
        if re.match(r"^:\w[\w -]*:(\s|$)", stripped):  # field lists/options (not inline roles like :ref:`x`)
            i += 1
            continue
        buf.append(stripped)
        i += 1
    flush()
    return out


def md_sections(raw: str) -> list[Section]:
    out: list[Section] = []
    path: list[tuple[int, str]] = []
    buf: list[str] = []
    in_code = False

    def flush() -> None:
        txt = "\n".join(buf).strip()
        if txt:
            out.append((" > ".join(t for _, t in path), txt))
        buf.clear()

    for line in raw.splitlines():
        s = line.strip()
        if s.startswith("```") or s.startswith("~~~"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if m:
            flush()
            lvl = len(m.group(1))
            path = [(lv, t) for lv, t in path if lv < lvl]
            path.append((lvl, _clean_inline(m.group(2)).strip("# ")))
            continue
        if s.startswith("|") and s.endswith("|"):  # tables: keep cells as text
            s = " ; ".join(c.strip() for c in s.strip("|").split("|") if c.strip() and not set(c.strip()) <= set("-: "))
        buf.append(_clean_inline(s))
    flush()
    return out


class _MainHTML(HTMLParser):
    """Collects text from the main article area, keeping h1-h4 as section markers."""

    SKIP = {"script", "style", "nav", "header", "footer", "aside", "noscript", "svg", "button", "form", "pre", "code",
            "devsite-toc", "devsite-feedback", "devsite-thumb-rating", "figure", "table"}
    MAIN_HINTS = ("devsite-article-body", "article-body", "bd-article", "main-content", "articleBody", "body")

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.depth_skip = 0
        self.in_main = 0
        self.main_seen = False
        self.parts: list[tuple[str, str]] = []  # (kind, text) kind in h|p
        self._cur: list[str] = []
        self._heading = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = (a.get("class") or "") + " " + (a.get("itemprop") or "") + " " + (a.get("role") or "")
        if tag in self.SKIP:
            self.depth_skip += 1
            return
        if tag in ("article", "main") or any(h in cls for h in self.MAIN_HINTS):
            self.in_main += 1
            self.main_seen = True
        if tag in ("h1", "h2", "h3", "h4"):
            self._end()
            self._heading = True
        elif tag in ("p", "li", "dd", "dt", "br", "div", "section"):
            self._end()

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.depth_skip = max(0, self.depth_skip - 1)
            return
        if tag in ("h1", "h2", "h3", "h4", "p", "li", "dd", "dt"):
            self._end()
        if tag in ("article", "main") and self.in_main:
            self.in_main -= 1

    def handle_data(self, data):
        if self.depth_skip:
            return
        self._cur.append(data)

    def _end(self) -> None:
        txt = re.sub(r"\s+", " ", "".join(self._cur)).strip()
        if txt:
            self.parts.append(("h" if self._heading else "p", txt))
        self._cur = []
        self._heading = False


def html_sections(raw: str) -> list[Section]:
    # keep only the article body when we can find it (Google devsite and Sphinx themes)
    m = re.search(r'<div[^>]*class="[^"]*devsite-article-body[^"]*"[^>]*>(.*?)<devsite-content-footer', raw, re.S) \
        or re.search(r"<article[^>]*>(.*)</article>", raw, re.S) or re.search(r"<main[^>]*>(.*)</main>", raw, re.S)
    body = m.group(1) if m else raw
    h1 = re.search(r"<h1[^>]*>(.*?)</h1>", raw, re.S)
    p = _MainHTML()
    p.feed(body)
    p._end()
    out: list[Section] = []
    title = re.sub(r"<[^>]+>|\s+", " ", h1.group(1)).strip() if h1 else ""
    title = re.split(r"\s+Stay organized with collections", title)[0].strip()
    head, buf = title, list[str]()
    for kind, txt in p.parts:
        if kind == "h":
            if buf:
                out.append((head, "\n".join(buf)))
            head, buf = (f"{title} > {txt}" if title and txt != title else txt), []
        elif len(txt) > 2 and not re.match(r"^(Key terms?|Note:|Help Center|Send feedback|Except as otherwise)", txt):
            buf.append(txt)
    if buf:
        out.append((head, "\n".join(buf)))
    return out


def wiki_sections(raw: str, title: str) -> list[Section]:
    out: list[Section] = []
    head, buf, drop = title, list[str](), False
    for line in raw.splitlines():
        m = re.match(r"^(={2,6})\s*(.*?)\s*\1\s*$", line.strip())
        if m:
            if buf and not drop:
                out.append((head, "\n".join(buf)))
            name = m.group(2)
            drop = name.lower() in DROP_SECTIONS
            head, buf = f"{title} > {name}", []
            continue
        if line.strip():
            buf.append(line.strip())
    if buf and not drop:
        out.append((head, "\n".join(buf)))
    return out


def to_sections(src: Source, raw: str) -> list[Section]:
    if src.format == "rst":
        secs = rst_sections(raw)
    elif src.format == "md":
        secs = md_sections(raw)
    elif src.format == "wikipedia":
        secs = wiki_sections(raw, src.title or unquote(src.url.rsplit("/wiki/", 1)[-1]).replace("_", " "))
    elif src.format == "html":
        secs = html_sections(raw)
    else:
        secs = md_sections(raw)
    return [(h, t) for h, t in secs if h.split(" > ")[-1].lower() not in DROP_SECTIONS]


# ------------------------------------------------------------------ chunking
def _words(s: str) -> int:
    return len(s.split())


def chunk_sections(src: Source, sections: list[Section], target_words: int = TARGET_WORDS) -> list[Chunk]:
    """Greedy paragraph packing per section; small trailing pieces merge into the previous chunk."""
    pieces: list[tuple[str, str]] = []
    for head, text in sections:
        paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=[-*•] )", text) if p.strip()]
        cur: list[str] = []
        n = 0
        for para in paras:
            para = re.sub(r"[ \t]+", " ", para.replace("\n", " "))
            w = _words(para)
            if w > target_words * 1.6:  # very long paragraph: split by sentences
                sents = re.split(r"(?<=[.!?])\s+", para)
                for s in sents:
                    if n + _words(s) > target_words and cur:
                        pieces.append((head, " ".join(cur)))
                        cur, n = [], 0
                    cur.append(s)
                    n += _words(s)
                continue
            if n + w > target_words and cur:
                pieces.append((head, "\n".join(cur)))
                cur, n = [], 0
            cur.append(para)
            n += w
        if cur:
            pieces.append((head, "\n".join(cur)))
    merged: list[tuple[str, str]] = []
    for head, text in pieces:
        if merged and (_words(text) < MIN_WORDS or _words(merged[-1][1]) < MIN_WORDS) \
                and _words(merged[-1][1]) + _words(text) <= target_words * 1.4:
            ph, pt = merged[-1]
            merged[-1] = (ph if _words(pt) >= _words(text) else head, pt + "\n" + (f"[{head.split(' > ')[-1]}] " if head != ph else "") + text)
        else:
            merged.append((head, text))
    out = []
    for i, (head, text) in enumerate(merged):
        if _words(text) < 25 or _formula_heavy(text):
            continue
        out.append(Chunk(id=f"{src.id}#{i:03d}", source_id=src.id, heading=head[:200], text=text.strip(),
                         url=src.url, license=src.license, disciplines=src.disciplines))
    limit = src.max_chunks if src.max_chunks is not None else (10 if src.format == "wikipedia" else None)
    return out[:limit] if limit else out


def _formula_heavy(text: str) -> bool:
    """Math-dense passages (LaTeX remnants, symbol soup) give the extractor nothing actionable."""
    if text.count("\\displaystyle") > 1:
        return True
    letters = sum(ch.isalpha() or ch.isspace() for ch in text)
    return letters / max(1, len(text)) < 0.82
