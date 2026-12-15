"""Controlled web-search MCP server with TTL SQLite cache, real providers, rate limiter, and page fetcher."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from mcp_servers.protocol import MCPServer, MCPTool
from son.paths import cache_dir


def _normalize_query(query: str) -> str:
    return " ".join(query.strip().lower().split())


def _extract_domain(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


class _TextHTMLParser(HTMLParser):
    """Strips script/style/noscript tags and extracts readable text + <title>."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        low = tag.lower()
        if low in ("script", "style", "noscript"):
            self._skip_depth += 1
        elif low == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in ("script", "style", "noscript") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif low == "title":
            self._in_title = False
        elif low in ("p", "div", "li", "h1", "h2", "h3", "h4", "br", "tr"):
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        cleaned = data.strip()
        if cleaned:
            self.text_parts.append(cleaned + " ")


class _DDGHTMLParser(HTMLParser):
    """Parses DuckDuckGo HTML search result links and snippets."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._cur: dict[str, str] | None = None
        self._in_a = False
        self._in_snippet = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = attr_map.get("class") or ""
        if tag == "a" and "result__a" in cls:
            href = attr_map.get("href") or ""
            if "uddg=" in href:
                qs = parse_qs(urlparse(href).query)
                if "uddg" in qs and qs["uddg"]:
                    href = unquote(qs["uddg"][0])
            self._cur = {"title": "", "url": href, "snippet": ""}
            self._in_a = True
        elif self._cur is not None and "result__snippet" in cls:
            self._in_snippet = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_a:
            self._in_a = False
        elif self._in_snippet and tag in ("a", "div", "span"):
            self._in_snippet = False
            if self._cur is not None:
                self.results.append(self._cur)
                self._cur = None

    def handle_data(self, data: str) -> None:
        if self._cur is None:
            return
        if self._in_a:
            self._cur["title"] += data
        elif self._in_snippet:
            self._cur["snippet"] += data


def extract_html_text(html_body: str, *, max_chars: int = 12_000) -> tuple[str, str]:
    parser = _TextHTMLParser()
    parser.feed(html_body)
    parser.close()
    title = " ".join("".join(parser.title_parts).split())
    lines = [" ".join(ln.split()) for ln in "".join(parser.text_parts).splitlines()]
    body = "\n".join(ln for ln in lines if ln)
    return title, body[:max_chars]


class TokenBucketRateLimiter:
    """Thread-safe token bucket limiter for external HTTP requests."""

    def __init__(
        self,
        *,
        rate_per_sec: float = 2.0,
        burst: int = 4,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.rate_per_sec = max(0.01, rate_per_sec)
        self.burst = max(1, burst)
        self._tokens = float(self.burst)
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._last = self._clock()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = self._clock()
                elapsed = max(0.0, now - self._last)
                self._last = now
                self._tokens = min(float(self.burst), self._tokens + elapsed * self.rate_per_sec)
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait_for = (1.0 - self._tokens) / self.rate_per_sec
            self._sleep(wait_for)


class WebSearchCache:
    """SQLite cache with TTL expiration, hit counters, and fetched page cache."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        ttl_seconds: float | None = None,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else (cache_dir() / "web_search_cache.db")
        self.ttl_seconds = ttl_seconds
        self._clock = clock_fn
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS search_cache (
                norm_query TEXT PRIMARY KEY,
                results_json TEXT NOT NULL,
                cached_at TEXT NOT NULL,
                cached_epoch REAL NOT NULL DEFAULT 0,
                hit_count INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS page_cache (
                url TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                fetched_at TEXT NOT NULL,
                fetched_epoch REAL NOT NULL DEFAULT 0
            );
            """
        )
        # Migrate older search_cache tables lacking cached_epoch / hit_count
        cols = {
            r["name"]
            for r in self._conn.execute("PRAGMA table_info(search_cache)").fetchall()
        }
        if "cached_epoch" not in cols:
            self._conn.execute(
                "ALTER TABLE search_cache ADD COLUMN cached_epoch REAL NOT NULL DEFAULT 0"
            )
        if "hit_count" not in cols:
            self._conn.execute(
                "ALTER TABLE search_cache ADD COLUMN hit_count INTEGER NOT NULL DEFAULT 0"
            )
        self._conn.commit()

    def __enter__(self) -> WebSearchCache:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    def get(self, query: str) -> list[dict[str, Any]] | None:
        norm = _normalize_query(query)
        with self._lock:
            row = self._conn.execute(
                "SELECT results_json, cached_epoch FROM search_cache WHERE norm_query = ?",
                (norm,),
            ).fetchone()
            if row is None:
                return None
            if self.ttl_seconds is not None and (self._clock() - float(row["cached_epoch"])) > self.ttl_seconds:
                self._conn.execute("DELETE FROM search_cache WHERE norm_query = ?", (norm,))
                self._conn.commit()
                return None
            self._conn.execute(
                "UPDATE search_cache SET hit_count = hit_count + 1 WHERE norm_query = ?",
                (norm,),
            )
            self._conn.commit()
            return json.loads(row["results_json"])

    def put(self, query: str, results: list[dict[str, Any]]) -> None:
        norm = _normalize_query(query)
        now_iso = datetime.now(timezone.utc).isoformat()
        epoch = self._clock()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO search_cache(norm_query, results_json, cached_at, cached_epoch, hit_count)
                VALUES (?, ?, ?, ?, 0)
                ON CONFLICT(norm_query) DO UPDATE SET
                    results_json = excluded.results_json,
                    cached_at = excluded.cached_at,
                    cached_epoch = excluded.cached_epoch
                """,
                (norm, json.dumps(results, ensure_ascii=False), now_iso, epoch),
            )
            self._conn.commit()

    def get_page(self, url: str) -> dict[str, str] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT url, title, text, fetched_epoch FROM page_cache WHERE url = ?", (url,)
            ).fetchone()
            if row is None:
                return None
            if self.ttl_seconds is not None and (self._clock() - float(row["fetched_epoch"])) > self.ttl_seconds:
                self._conn.execute("DELETE FROM page_cache WHERE url = ?", (url,))
                self._conn.commit()
                return None
            return {"url": str(row["url"]), "title": str(row["title"]), "text": str(row["text"])}

    def put_page(self, url: str, title: str, text: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        epoch = self._clock()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO page_cache(url, title, text, fetched_at, fetched_epoch)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    title = excluded.title,
                    text = excluded.text,
                    fetched_at = excluded.fetched_at,
                    fetched_epoch = excluded.fetched_epoch
                """,
                (url, title, text, now_iso, epoch),
            )
            self._conn.commit()

    def stats(self) -> dict[str, int]:
        with self._lock:
            q_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(hit_count), 0) AS hits FROM search_cache"
            ).fetchone()
            p_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM page_cache").fetchone()
            return {
                "cached_queries": int(q_row["cnt"]),
                "total_hits": int(q_row["hits"]),
                "cached_pages": int(p_row["cnt"]),
            }


class SearchProvider(ABC):
    name: str

    @abstractmethod
    def search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        ...


class SearXNGProvider(SearchProvider):
    name = "searxng"

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport

    def search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
            resp = client.get(
                f"{self.base_url}/search",
                params={"q": query, "format": "json"},
            )
            resp.raise_for_status()
            rows = resp.json().get("results") or []
        return [
            {
                "title": str(r.get("title", "")),
                "url": str(r.get("url", "")),
                "snippet": str(r.get("content") or r.get("snippet") or ""),
            }
            for r in rows[:max_results]
        ]


class TavilyProvider(SearchProvider):
    name = "tavily"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.tavily.com",
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport

    def search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
            resp = client.post(
                f"{self.base_url}/search",
                json={"api_key": self.api_key, "query": query, "max_results": max_results},
            )
            resp.raise_for_status()
            rows = resp.json().get("results") or []
        return [
            {
                "title": str(r.get("title", "")),
                "url": str(r.get("url", "")),
                "snippet": str(r.get("content") or r.get("snippet") or ""),
            }
            for r in rows[:max_results]
        ]


class BraveSearchProvider(SearchProvider):
    name = "brave"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.search.brave.com/res/v1/web/search",
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self._transport = transport

    def search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
            resp = client.get(
                self.base_url,
                params={"q": query, "count": max_results},
                headers={"X-Subscription-Token": self.api_key, "Accept": "application/json"},
            )
            resp.raise_for_status()
            rows = ((resp.json().get("web") or {}).get("results")) or []
        return [
            {
                "title": str(r.get("title", "")),
                "url": str(r.get("url", "")),
                "snippet": str(r.get("description") or ""),
            }
            for r in rows[:max_results]
        ]


class DuckDuckGoHTMLProvider(SearchProvider):
    name = "duckduckgo_html"

    def __init__(
        self,
        *,
        endpoint: str = "https://html.duckduckgo.com/html/",
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.timeout = timeout
        self._transport = transport

    def search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
            resp = client.post(
                self.endpoint,
                data={"q": query},
                headers={"User-Agent": "Mozilla/5.0 (compatible; SCP079-Bot/1.0)"},
            )
            resp.raise_for_status()
            html = resp.text
        parser = _DDGHTMLParser()
        parser.feed(html)
        parser.close()
        return parser.results[:max_results]


class FallbackSearchProvider(SearchProvider):
    name = "fallback_chain"

    def __init__(self, providers: list[SearchProvider]) -> None:
        self.providers = list(providers)

    def search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        last_err: Exception | None = None
        for prov in self.providers:
            try:
                return prov.search(query, max_results)
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            raise last_err
        return []


SearchProviderFn = Callable[[str, int], list[dict[str, Any]]]


def _default_offline_search(query: str, max_results: int) -> list[dict[str, Any]]:
    del max_results
    return [
        {
            "title": f"Reference medical search result for: {query}",
            "url": "https://pubmed.ncbi.nlm.nih.gov/",
            "snippet": f"Offline controlled web-search placeholder summary for query '{query}'.",
        }
    ]


class WebPageFetcher:
    """Fetches and extracts readable page text subject to domain policy, rate limit, and cache."""

    def __init__(
        self,
        *,
        cache: WebSearchCache,
        allowed_domains: tuple[str, ...] = (),
        blocked_domains: tuple[str, ...] = ("ads.example.com",),
        rate_limiter: TokenBucketRateLimiter | None = None,
        timeout: float = 15.0,
        max_chars: int = 12_000,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.cache = cache
        self.allowed_domains = tuple(d.lower() for d in allowed_domains)
        self.blocked_domains = tuple(d.lower() for d in blocked_domains)
        self.rate_limiter = rate_limiter
        self.timeout = timeout
        self.max_chars = max_chars
        self._transport = transport

    def _is_domain_allowed(self, url: str) -> bool:
        domain = _extract_domain(url)
        if not domain:
            return False
        if any(domain == b or domain.endswith(f".{b}") for b in self.blocked_domains):
            return False
        if self.allowed_domains and not any(
            domain == a or domain.endswith(f".{a}") for a in self.allowed_domains
        ):
            return False
        return True

    def fetch(self, url: str, *, max_chars: int | None = None) -> dict[str, Any]:
        if not self._is_domain_allowed(url):
            return {"success": False, "blocked": True, "url": url, "error": "Domain disallowed by policy"}
        cached = self.cache.get_page(url)
        limit = max_chars or self.max_chars
        if cached is not None:
            return {"success": True, "cached": True, "url": url, "title": cached["title"], "text": cached["text"][:limit]}
        if self.rate_limiter is not None:
            self.rate_limiter.acquire()
        with httpx.Client(timeout=self.timeout, transport=self._transport, follow_redirects=True) as client:
            resp = client.get(url, headers={"User-Agent": "Mozilla/5.0 (compatible; SCP079-Bot/1.0)"})
            resp.raise_for_status()
            ctype = (resp.headers.get("content-type") or "").lower()
            if "html" in ctype or "<html" in resp.text[:400].lower():
                title, text = extract_html_text(resp.text, max_chars=self.max_chars)
            else:
                title, text = "", resp.text[: self.max_chars]
        self.cache.put_page(url, title, text)
        return {"success": True, "cached": False, "url": url, "title": title, "text": text[:limit]}


class WebSearchService:
    """Controlled web search enforcing local SQLite caching, rate limiting, domain policy, and budget."""

    def __init__(
        self,
        *,
        cache: WebSearchCache | None = None,
        search_fn: SearchProviderFn | None = None,
        provider: SearchProvider | None = None,
        allowed_domains: tuple[str, ...] = (),
        blocked_domains: tuple[str, ...] = ("ads.example.com",),
        max_external_calls: int = 20,
        rate_limiter: TokenBucketRateLimiter | None = None,
        page_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.cache = cache or WebSearchCache()
        if provider is not None:
            self.search_fn: SearchProviderFn = provider.search
        else:
            self.search_fn = search_fn or _default_offline_search
        self.allowed_domains = tuple(d.lower() for d in allowed_domains)
        self.blocked_domains = tuple(d.lower() for d in blocked_domains)
        self.max_external_calls = max_external_calls
        self.external_calls_made = 0
        self.rate_limiter = rate_limiter
        self.fetcher = WebPageFetcher(
            cache=self.cache,
            allowed_domains=self.allowed_domains,
            blocked_domains=self.blocked_domains,
            rate_limiter=self.rate_limiter,
            transport=page_transport,
        )

    def _filter_results(self, raw: list[dict[str, Any]], max_results: int) -> list[dict[str, Any]]:
        filtered: list[dict[str, Any]] = []
        for item in raw:
            url = str(item.get("url", ""))
            domain = _extract_domain(url)
            if any(domain == b or domain.endswith(f".{b}") for b in self.blocked_domains):
                continue
            if self.allowed_domains and not any(
                domain == a or domain.endswith(f".{a}") for a in self.allowed_domains
            ):
                continue
            filtered.append(
                {
                    "title": str(item.get("title", "")),
                    "url": url,
                    "domain": domain,
                    "snippet": str(item.get("snippet", "")),
                }
            )
            if len(filtered) >= max_results:
                break
        return filtered

    def search(self, query: str, *, max_results: int = 5) -> dict[str, Any]:
        cached_rows = self.cache.get(query)
        if cached_rows is not None:
            return {
                "cached": True,
                "query": query,
                "external_calls_made": self.external_calls_made,
                "results": cached_rows[:max_results],
            }

        if self.external_calls_made >= self.max_external_calls:
            return {
                "cached": False,
                "query": query,
                "budget_exceeded": True,
                "results": [],
            }

        if self.rate_limiter is not None:
            self.rate_limiter.acquire()

        self.external_calls_made += 1
        raw = self.search_fn(query, max_results)
        filtered = self._filter_results(raw, max_results)
        self.cache.put(query, filtered)
        return {
            "cached": False,
            "query": query,
            "external_calls_made": self.external_calls_made,
            "results": filtered,
        }

    def fetch_page(self, url: str, *, max_chars: int | None = None) -> dict[str, Any]:
        if self.external_calls_made >= self.max_external_calls and self.cache.get_page(url) is None:
            return {"success": False, "budget_exceeded": True, "url": url}
        res = self.fetcher.fetch(url, max_chars=max_chars)
        if res.get("success") and not res.get("cached"):
            self.external_calls_made += 1
        return res


def build_web_search_server(service: WebSearchService | None = None) -> MCPServer:
    svc = service or WebSearchService()
    server = MCPServer("web-search-mcp")

    def _search_handler(args: dict[str, Any]) -> dict[str, Any]:
        return svc.search(
            str(args.get("query", "")),
            max_results=int(args.get("max_results", 5)),
        )

    def _fetch_handler(args: dict[str, Any]) -> dict[str, Any]:
        return svc.fetch_page(
            str(args.get("url", "")),
            max_chars=args.get("max_chars"),
        )

    server.register_tool(
        MCPTool(
            name="web_search",
            description="Controlled medical web search with SQLite cache and domain policy.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["query"],
            },
            handler=_search_handler,
        )
    )
    server.register_tool(
        MCPTool(
            name="web_fetch_page",
            description="Fetch and extract clean text from an allowed medical guideline/literature URL.",
            input_schema={
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "max_chars": {"type": "integer"},
                },
                "required": ["url"],
            },
            handler=_fetch_handler,
        )
    )
    return server


if __name__ == "__main__":
    svc = WebSearchService()
    try:
        build_web_search_server(svc).serve_stdio()
    finally:
        svc.cache.close()
