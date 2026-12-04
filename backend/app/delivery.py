"""Delivery stats computed from the transcript in plain Python.

These are deterministic on purpose: pace and filler counts don't need an LLM,
and computing them in code means they're exact and free.
"""

import re

from pydantic import BaseModel

# Multi-word fillers first so their words aren't double-counted.
# "like" is left out: too often a real word ("things like inflation").
FILLERS = ["you know", "kind of", "sort of", "i mean", "um", "uh", "basically", "literally", "actually"]

# Comfortable speaking pace for explaining something (words per minute)
PACE_RANGE = (130, 170)


class DeliveryStats(BaseModel):
    word_count: int
    duration_seconds: float
    words_per_minute: int
    pace: str  # "too slow" | "good" | "too fast"
    filler_count: int
    fillers: dict[str, int]


def count_fillers(transcript: str) -> dict[str, int]:
    text = " " + re.sub(r"[^\w\s']", " ", transcript.lower()) + " "
    counts: dict[str, int] = {}
    for filler in FILLERS:
        n = len(re.findall(rf"(?<=\s){re.escape(filler)}(?=\s)", text))
        if n:
            counts[filler] = n
            text = re.sub(rf"(?<=\s){re.escape(filler)}(?=\s)", " ", text)
    return counts


def delivery_stats(transcript: str, duration_seconds: float) -> DeliveryStats:
    words = len(transcript.split())
    minutes = max(duration_seconds, 1) / 60
    wpm = round(words / minutes)
    low, high = PACE_RANGE
    pace = "too slow" if wpm < low else "too fast" if wpm > high else "good"
    fillers = count_fillers(transcript)
    return DeliveryStats(
        word_count=words,
        duration_seconds=round(duration_seconds, 1),
        words_per_minute=wpm,
        pace=pace,
        filler_count=sum(fillers.values()),
        fillers=fillers,
    )
