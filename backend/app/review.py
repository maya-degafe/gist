"""Transcribe a talk and review it against sources.

Pipeline:
1. transcribe()  - Gemini listens to the audio and returns a verbatim transcript.
2. fact_check()  - an agent loop. The model extracts the speaker's claims, checks them
                   against the reading, and calls Wikipedia tools for claims the
                   reading doesn't cover. Every tool call is logged so the UI can show it.
3. write_review() - a final call with a strict JSON schema turns the agent's notes into
                   scores and feedback the frontend can render.
"""

import json
from typing import Literal

from google.genai import types
from pydantic import BaseModel, Field

from app.wiki import ArticleNotFound, WikiClient

MAX_TOOL_ROUNDS = 4

AUDIO_TYPES = {"audio/webm", "audio/ogg", "audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp4", "audio/aac"}


# ---------- schemas ----------

class ClaimCheck(BaseModel):
    claim: str = Field(description="The speaker's claim, paraphrased briefly")
    verdict: Literal["supported", "contradicted", "unverified"]
    evidence: str = Field(description="One sentence citing what the source says")
    source: str | None = Field(None, description="Wikipedia article title used, if any")


class Review(BaseModel):
    headline: str = Field(description="One sentence overall verdict")
    accuracy: int = Field(ge=1, le=5)
    coverage: int = Field(ge=1, le=5)
    structure: int = Field(ge=1, le=5)
    claims: list[ClaimCheck]
    missed_key_ideas: list[str] = Field(description="Important ideas from the reading the speaker left out")
    structure_feedback: str
    next_time: list[str] = Field(description="Up to 3 specific things to do differently next round")


class ToolCallLog(BaseModel):
    tool: str
    args: dict
    result_preview: str


# ---------- step 1: transcription ----------

TRANSCRIBE_PROMPT = (
    "Transcribe this recording verbatim. Keep filler words (um, uh, like, you know) "
    "and false starts exactly as spoken. Return only the transcript text."
)


async def transcribe(client, model: str, audio: bytes, mime_type: str) -> str:
    resp = await client.aio.models.generate_content(
        model=model,
        contents=[types.Part.from_bytes(data=audio, mime_type=mime_type), TRANSCRIBE_PROMPT],
    )
    return (resp.text or "").strip()


# ---------- step 2: fact-check agent ----------

FACT_CHECK_SYSTEM = """You are a fact-checking coach for 1-minute spoken explanations.
The speaker read the SOURCE article for 5 minutes, then explained the topic aloud.

Do this:
1. List each factual claim in the TRANSCRIPT. Ignore opinions, filler and framing.
2. Check each claim against the SOURCE first.
3. If the SOURCE doesn't cover a claim, use the tools to check Wikipedia. Do not
   mark a claim wrong just because the SOURCE is silent on it.
4. Be fair about simplification: a correct simplification is supported; a
   simplification that changes the meaning is contradicted.
5. Note which central ideas of the SOURCE the speaker left out.

When finished, write your notes as plain text: each claim with a verdict
(supported / contradicted / unverified), the evidence, and the article used."""

TOOLS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_wikipedia",
            description="Search Wikipedia. Returns titles and short snippets.",
            parameters_json_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        ),
        types.FunctionDeclaration(
            name="read_wikipedia",
            description="Read the opening of a Wikipedia article by exact title.",
            parameters_json_schema={
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
            },
        ),
    ]
)


async def run_tool(wiki: WikiClient, name: str, args: dict) -> dict:
    try:
        if name == "search_wikipedia":
            hits = await wiki.search(args["query"])
            return {"results": [h.model_dump() for h in hits]}
        if name == "read_wikipedia":
            article = await wiki.get_article(args["title"], word_limit=600)
            return {"title": article.title, "text": article.text}
        return {"error": f"unknown tool {name}"}
    except ArticleNotFound:
        return {"error": f"no article titled {args.get('title')!r}"}
    except Exception as e:  # tool failures go back to the model, not the user
        return {"error": str(e)}


async def fact_check(
    client, model: str, wiki: WikiClient, source_title: str, source_text: str, transcript: str
) -> tuple[str, list[ToolCallLog]]:
    contents: list = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(
                text=f"SOURCE ({source_title}):\n{source_text}\n\nTRANSCRIPT:\n{transcript}"
            )],
        )
    ]
    config = types.GenerateContentConfig(
        system_instruction=FACT_CHECK_SYSTEM,
        tools=[TOOLS],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    trace: list[ToolCallLog] = []

    for _ in range(MAX_TOOL_ROUNDS + 1):
        resp = await client.aio.models.generate_content(model=model, contents=contents, config=config)
        calls = resp.function_calls or []
        if not calls:
            return (resp.text or "").strip(), trace

        contents.append(resp.candidates[0].content)
        result_parts = []
        for call in calls:
            args = dict(call.args or {})
            result = await run_tool(wiki, call.name, args)
            trace.append(ToolCallLog(tool=call.name, args=args, result_preview=json.dumps(result)[:200]))
            result_parts.append(types.Part.from_function_response(name=call.name, response=result))
        # The Gemini API takes function results back in a user-role turn.
        contents.append(types.Content(role="user", parts=result_parts))

    # Out of tool budget: ask for notes with what it has.
    config.tools = None
    contents.append(types.Content(role="user", parts=[types.Part.from_text(
        text="Tool budget used up. Write your notes now with the evidence you have."
    )]))
    resp = await client.aio.models.generate_content(model=model, contents=contents, config=config)
    return (resp.text or "").strip(), trace


# ---------- step 3: structured review ----------

REVIEW_SYSTEM = """Turn fact-check notes into a review for the speaker.
Scores (1-5):
- accuracy: 5 = no contradicted claims; 1 = core idea explained wrongly.
- coverage: 5 = hit the central ideas of the source; 1 = missed what the topic is about.
- structure: 5 = clear point first, then how/why, then why it matters; 1 = no discernible order.
Be specific: quote or paraphrase what they actually said. No generic advice like
"add more examples" unless you say which example. Keep next_time to 3 items max."""


async def write_review(
    client, model: str, source_title: str, source_text: str, transcript: str, notes: str
) -> Review:
    resp = await client.aio.models.generate_content(
        model=model,
        contents=(
            f"SOURCE ({source_title}):\n{source_text}\n\n"
            f"TRANSCRIPT:\n{transcript}\n\nFACT-CHECK NOTES:\n{notes}"
        ),
        config=types.GenerateContentConfig(
            system_instruction=REVIEW_SYSTEM,
            response_mime_type="application/json",
            response_schema=Review,
        ),
    )
    if isinstance(resp.parsed, Review):
        return resp.parsed
    return Review.model_validate_json(resp.text)
