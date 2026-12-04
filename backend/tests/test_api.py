import random

import pytest
from fastapi.testclient import TestClient

from app.main import app, get_wiki
from app.topics import TOPICS, all_topics, pick_topic
from app.wiki import Article, ArticleNotFound


class FakeWiki:
    def __init__(self, missing=False):
        self.missing = missing

    async def get_article(self, title):
        if self.missing:
            raise ArticleNotFound(title)
        return Article(title=title, url="https://example.org", text="Some text.", word_count=2)


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_topics_have_no_duplicates():
    titles = [t for _, t in all_topics()]
    assert len(titles) == len(set(titles))


def test_pick_topic_respects_category():
    cat, title = pick_topic("science", random.Random(0))
    assert cat == "science" and title in TOPICS["science"]


def test_topic_endpoint_returns_reading_material(client):
    app.dependency_overrides[get_wiki] = lambda: FakeWiki()
    body = client.get("/api/topic", params={"category": "economics"}).json()

    assert body["category"] == "economics"
    assert body["topic"] in TOPICS["economics"]
    assert body["reading_seconds"] == 300 and body["speaking_seconds"] == 60
    assert body["source"]["text"] == "Some text."


def test_topic_endpoint_unknown_category_is_404(client):
    app.dependency_overrides[get_wiki] = lambda: FakeWiki()
    assert client.get("/api/topic", params={"category": "astrology"}).status_code == 404


def test_topic_endpoint_missing_article_is_502(client):
    app.dependency_overrides[get_wiki] = lambda: FakeWiki(missing=True)
    assert client.get("/api/topic").status_code == 502