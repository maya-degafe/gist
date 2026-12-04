from collections.abc import AsyncIterator
from functools import lru_cache

import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.delivery import DeliveryStats, delivery_stats
from app.review import AUDIO_TYPES, Review, ToolCallLog, fact_check, transcribe, write_review
from app.topics import TOPICS, pick_topic
from app.wiki import Article, ArticleNotFound, WikiClient

MAX_AUDIO_MB = 10

settings = get_settings()

app = FastAPI(title="Rundown API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def get_wiki() -> AsyncIterator[WikiClient]:
    headers = {"User-Agent": get_settings().wiki_user_agent}
    async with httpx.AsyncClient(headers=headers, timeout=10) as http:
        yield WikiClient(http)


@lru_cache
def get_genai() -> genai.Client:
    return genai.Client(api_key=get_settings().gemini_api_key)


class TopicResponse(BaseModel):
    category: str
    topic: str
    reading_seconds: int
    speaking_seconds: int
    source: Article


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/categories")
def categories() -> list[str]:
    return list(TOPICS)


@app.get("/api/topic", response_model=TopicResponse)
async def topic(category: str | None = None, wiki: WikiClient = Depends(get_wiki)):
    try:
        cat, title = pick_topic(category)
    except KeyError:
        raise HTTPException(404, f"Unknown category: {category}")

    try:
        article = await wiki.get_article(title)
    except ArticleNotFound:
        raise HTTPException(502, f"Couldn't load the article for {title!r}.")
    except httpx.HTTPError:
        raise HTTPException(502, "Wikipedia is unreachable right now. Try again.")

    return TopicResponse(
        category=cat, topic=article.title, reading_seconds=300, speaking_seconds=60, source=article
    )


class ReviewResponse(BaseModel):
    topic: str
    transcript: str
    delivery: DeliveryStats
    review: Review
    tool_calls: list[ToolCallLog]


@app.post("/api/review", response_model=ReviewResponse)
async def review(
    audio: UploadFile = File(...),
    topic: str = Form(...),
    duration_seconds: float = Form(..., gt=0, le=120),
    wiki: WikiClient = Depends(get_wiki),
    client: genai.Client = Depends(get_genai),
    settings: Settings = Depends(get_settings),
):
    # Browsers send e.g. "audio/webm;codecs=opus"; Gemini wants the bare type.
    mime = (audio.content_type or "").split(";")[0].strip()
    if mime not in AUDIO_TYPES:
        raise HTTPException(415, f"Unsupported audio type: {mime or 'unknown'}")

    data = await audio.read()
    if len(data) > MAX_AUDIO_MB * 1024 * 1024:
        raise HTTPException(413, f"Recording must be under {MAX_AUDIO_MB} MB.")

    # Re-fetch the reading server-side so the review always uses the real source.
    try:
        source = await wiki.get_article(topic)
    except (ArticleNotFound, httpx.HTTPError):
        raise HTTPException(502, "Couldn't load the source article for review.")

    transcript = await transcribe(client, settings.model, data, mime)
    if len(transcript.split()) < 10:
        raise HTTPException(422, "Couldn't hear enough to review. Check your mic and try again.")

    notes, trace = await fact_check(client, settings.model, wiki, source.title, source.text, transcript)
    result = await write_review(client, settings.model, source.title, source.text, transcript, notes)

    return ReviewResponse(
        topic=source.title,
        transcript=transcript,
        delivery=delivery_stats(transcript, duration_seconds),
        review=result,
        tool_calls=trace,
    )
