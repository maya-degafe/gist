"""Small async client for the Wikipedia Action API.

Used two ways:
- to build the reading material for a round (get_article)
- later, as tools the review agent can call to fact-check claims (search, get_article)
"""

import re

import httpx
from pydantic import BaseModel

API_URL = "https://en.wikipedia.org/w/api.php"

# ~5 minutes of reading at ~230 words per minute
READING_WORD_LIMIT = 1100


class Article(BaseModel):
    title: str
    url: str
    text: str
    word_count: int


class SearchHit(BaseModel):
    title: str
    snippet: str


class ArticleNotFound(Exception):
    pass


def truncate_words(text: str, limit: int) -> str:
    """Cut text to `limit` words, ending on a paragraph boundary when possible."""
    words = text.split()
    if len(words) <= limit:
        return text.strip()

    kept, count = [], 0
    for para in text.split("\n"):
        n = len(para.split())
        if count + n > limit:
            break
        kept.append(para)
        count += n

    if kept:
        return "\n".join(kept).strip()
    return " ".join(words[:limit])  # first paragraph alone is too long


class WikiClient:
    def __init__(self, http: httpx.AsyncClient):
        self.http = http

    async def get_article(self, title: str, word_limit: int = READING_WORD_LIMIT) -> Article:
        resp = await self.http.get(
            API_URL,
            params={
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "redirects": 1,
                "titles": title,
                "format": "json",
                "formatversion": 2,
            },
        )
        resp.raise_for_status()
        pages = resp.json()["query"]["pages"]
        page = pages[0]
        if page.get("missing") or not page.get("extract"):
            raise ArticleNotFound(title)

        text = truncate_words(page["extract"], word_limit)
        resolved = page["title"]
        return Article(
            title=resolved,
            url=f"https://en.wikipedia.org/wiki/{resolved.replace(' ', '_')}",
            text=text,
            word_count=len(text.split()),
        )

    async def search(self, query: str, limit: int = 3) -> list[SearchHit]:
        resp = await self.http.get(
            API_URL,
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": limit,
                "format": "json",
                "formatversion": 2,
            },
        )
        resp.raise_for_status()
        return [
            SearchHit(title=h["title"], snippet=_strip_tags(h["snippet"]))
            for h in resp.json()["query"]["search"]
        ]


def _strip_tags(html: str) -> str:
    # Search snippets wrap matches in <span class="searchmatch">; drop the markup.
    return re.sub(r"<[^>]+>", "", html)