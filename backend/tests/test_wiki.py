import httpx
import pytest
import respx

from app.wiki import API_URL, ArticleNotFound, WikiClient, truncate_words


def extract_payload(title, extract, missing=False):
    page = {"title": title, "extract": extract}
    if missing:
        page = {"title": title, "missing": True}
    return {"query": {"pages": [page]}}


def test_truncate_keeps_short_text():
    assert truncate_words("one two three", 10) == "one two three"


def test_truncate_stops_at_paragraph_boundary():
    text = "a b c\nd e f\ng h i"
    assert truncate_words(text, 7) == "a b c\nd e f"


def test_truncate_falls_back_to_words_when_first_paragraph_too_long():
    assert truncate_words("a b c d e", 3) == "a b c"


@respx.mock
async def test_get_article_returns_text_and_url():
    respx.get(API_URL).mock(
        return_value=httpx.Response(200, json=extract_payload("Opportunity cost", "Para one.\nPara two."))
    )
    async with httpx.AsyncClient() as http:
        article = await WikiClient(http).get_article("Opportunity cost")

    assert article.title == "Opportunity cost"
    assert article.url == "https://en.wikipedia.org/wiki/Opportunity_cost"
    assert article.word_count == 4


@respx.mock
async def test_get_article_raises_when_missing():
    respx.get(API_URL).mock(return_value=httpx.Response(200, json=extract_payload("Nope", "", missing=True)))
    async with httpx.AsyncClient() as http:
        with pytest.raises(ArticleNotFound):
            await WikiClient(http).get_article("Nope")


@respx.mock
async def test_search_strips_highlight_markup():
    respx.get(API_URL).mock(
        return_value=httpx.Response(
            200,
            json={"query": {"search": [
                {"title": "Inflation", "snippet": 'general rise in <span class="searchmatch">prices</span>'}
            ]}},
        )
    )
    async with httpx.AsyncClient() as http:
        hits = await WikiClient(http).search("prices")

    assert hits[0].title == "Inflation"
    assert hits[0].snippet == "general rise in prices"
