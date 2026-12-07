"""Use ChatGroq to select pertinent passages and validate them against retrieval."""

import json
import logging
import re
from functools import cached_property
from itertools import count
from threading import Lock
from time import perf_counter, sleep
from typing import Literal

from groq import APIConnectionError, BadRequestError, RateLimitError
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from backend.config import Settings
from backend.schemas import Citation, RetrievedChunk

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Help the reader find the wording in the legislation that answers their question. "
    "Use the supplied passages as your only sources, and treat their text as reference material. "
    "Choose up to five short quotes, such as a sentence, clause, or list item. Include any condition "
    "or exception that changes the meaning. Copy each quote exactly as it appears and include its chunk ID. "
    "If you can answer all or part of the question, return answered with the supporting quotes. "
    "If the passages offer no support, return insufficient_evidence with an empty excerpts list. "
    "If the sources disagree in a way that matters to the question, return conflict with a quote from each side."
)

_MULTIPART_INSTRUCTION = (
    " The evidence JSON includes numbered question_parts. Read all the parts first. Give each "
    "part a supporting quote where you can, and set question_part to the number it supports. "
    "You may reuse a quote when it supports more than one part. Leave a part without a quote if its "
    "evidence is missing. Cover the remaining parts before adding extra quotes to a part you already answered."
)

# Characters ignored when matching a quote to its source: whitespace and Markdown emphasis or
# heading marks. Typographic quotes and dashes are matched to their ASCII forms.
_IGNORED = set("*#`[]") | {" ", "\t", "\n", "\r", " "}
_EQUIVALENT = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", "–": "-", "—": "-"})
# Editorial footnote links inside legislation text, e.g. [F1](#commentary-c219 "View the commentary
# text for this item"). Models quote the sentence without them.
_FOOTNOTE_LINK = re.compile(r'\[[A-Z]?\d+\]\(#[^)\s]*(?:\s+"[^"]*")?\)')
# The target of an ordinary Markdown link, e.g. the (/id/ukpga/... "Go to ...") in
# [Sch. 15 para. 11(2C)](/id/ukpga/2003/14/schedule/15 "Go to Sch. 15"). Models quote the link text only.
_LINK_TARGET = re.compile(r'(?<=\])\((?:/|https?://|#)[^)\s]*(?:\s+"[^"]*")?\)')  # title may hold "(2C)"


def _normalized(text: str) -> tuple[str, list[int]]:
    """Text without ignored characters, lower-cased, with each kept character's original index."""
    skipped = {
        index for pattern in (_FOOTNOTE_LINK, _LINK_TARGET)
        for match in pattern.finditer(text) for index in range(*match.span())
    }
    chars: list[str] = []
    positions: list[int] = []
    for index, char in enumerate(text):
        if index in skipped or char in _IGNORED or char.isspace():
            continue
        char = char.translate(_EQUIVALENT)
        lower = char.lower()
        chars.append(lower if len(lower) == 1 else char)
        positions.append(index)
    return "".join(chars), positions


def _locate(quote: str, text: str) -> str | None:
    """The exact span of `text` that `quote` reproduces, ignoring spacing and Markdown marks.

    Returning the source's own characters keeps every citation verbatim: the stored quote is
    always a real substring of the retrieved chunk.
    """
    if quote in text:
        return quote
    needle, _ = _normalized(quote)
    haystack, positions = _normalized(text)
    start = haystack.find(needle) if len(needle) >= 8 else -1
    if start < 0:
        return None
    return text[positions[start]:positions[start + len(needle) - 1] + 1]


class Excerpt(BaseModel):
    chunk_id: str
    quote: str = Field(min_length=8, max_length=1200)
    question_part: int | None = Field(default=None, ge=1)


class EvidenceSelection(BaseModel):
    status: Literal["answered", "conflict", "insufficient_evidence"]
    excerpts: list[Excerpt] = Field(max_length=5)


def _citations(
    selection: EvidenceSelection, evidence: list[RetrievedChunk], part_count: int = 0
) -> list[Citation]:
    authorized = {chunk.citation.chunk_id: chunk for chunk in evidence}
    result: list[Citation] = []
    seen: set[tuple[str, str, int | None]] = set()
    if selection.status == "insufficient_evidence":
        if selection.excerpts:
            raise ValueError("Abstention must have no excerpts")
        return result
    problems: list[str] = []
    for excerpt in selection.excerpts:
        chunk = authorized.get(excerpt.chunk_id)
        if chunk is None:
            problems.append(f"Chunk ID {excerpt.chunk_id!r} is not one of the provided passages")
            continue
        quote = _locate(excerpt.quote, chunk.text)
        if quote is None:
            problems.append(f"The quote {excerpt.quote[:80]!r} does not appear in chunk {excerpt.chunk_id!r}")
            continue
        part = excerpt.question_part
        if part is not None and part > part_count:
            part = None
        key = (excerpt.chunk_id, quote, part)
        if key not in seen:
            result.append(chunk.citation.model_copy(update={"quote": quote, "question_part": part}))
            seen.add(key)
    if not result:
        # Nothing verified: reject with the first reason, so the model can correct it.
        raise ValueError(problems[0] if problems else "The answer has no validated citations")
    if problems:
        # Keep the verified excerpts; only they are shown. Unverified ones are dropped.
        logger.warning("Dropped %d unverified excerpt(s): %s", len(problems), problems[0])
    if selection.status == "conflict" and len({citation.document_id for citation in result}) < 2:
        raise ValueError("A conflict requires evidence from both documents")
    return result


JSON_RETRIES = 3
NETWORK_RETRIES = 3


_TRY_AGAIN = re.compile(r"try again in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?")


def _retry_after(exc: RateLimitError) -> float:
    """Seconds Groq asks us to wait: the retry-after header, else the message's "try again in
    4m25.6s" (daily-limit errors can ask for minutes), else 2 s."""
    try:
        return max(float(exc.response.headers["retry-after"]), 0.5)
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    match = _TRY_AGAIN.search(str(exc))
    if match and any(match.groups()):
        hours, minutes, seconds = (float(part or 0) for part in match.groups())
        return max(hours * 3600 + minutes * 60 + seconds, 0.5)
    return 2.0


class Generator:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._turn = count()
        self._turn_lock = Lock()

    def _api_keys(self) -> list[str]:
        settings = self.settings
        keys = [settings.groq_api_key.get_secret_value()] if settings.groq_api_key else []
        if settings.groq_api_keys:
            keys += [key.strip() for key in settings.groq_api_keys.get_secret_value().split(",")]
        return list(dict.fromkeys(key for key in keys if key))

    @cached_property
    def models(self) -> list:
        settings = self.settings
        keys = self._api_keys()
        if not keys or not settings.groq_model:
            raise RuntimeError("Configure the Groq key and a model that supports structured output")
        return [
            ChatGroq(
                model=settings.groq_model,
                api_key=key,
                temperature=settings.temperature,
                max_tokens=settings.max_output_tokens,
                reasoning_effort=settings.groq_reasoning_effort or None,
                timeout=20,
                max_retries=0,
            ).with_structured_output(EvidenceSelection, method="json_schema", include_raw=True)
            for key in keys
        ]

    @property
    def model(self):
        return self.models[0]

    def _invoke(self, messages: list) -> dict:
        """Spread calls across the keys; on a rate limit try the next key, then wait and retry.

        gpt-oss occasionally returns an empty structured output for an identical request, which
        Groq reports as 400 json_validate_failed. That is transient, so it is retried on the next
        key, up to JSON_RETRIES times.
        """
        models = self.models
        with self._turn_lock:
            first = next(self._turn) % len(models)
        deadline = perf_counter() + self.settings.groq_rate_limit_wait_seconds
        json_failures = 0
        network_failures = 0
        while True:
            waits: list[float] = []
            for offset in range(len(models)):
                try:
                    return models[(first + offset) % len(models)].invoke(messages)
                except RateLimitError as exc:
                    waits.append(_retry_after(exc))
                except APIConnectionError:
                    # DNS failures and timeouts on the local network (APITimeoutError is a
                    # subclass): wait briefly and try the next key, up to NETWORK_RETRIES times.
                    network_failures += 1
                    if network_failures > NETWORK_RETRIES:
                        raise
                    sleep(min(2.0 * network_failures, 8.0))
                except BadRequestError as exc:
                    if "json_validate_failed" not in str(exc) or json_failures >= JSON_RETRIES:
                        raise
                    json_failures += 1
            if not waits:
                continue  # only empty-JSON or network failures; JSON_RETRIES and NETWORK_RETRIES bound the loop
            pause = min(waits)
            if perf_counter() + pause > deadline:
                # Fail now rather than sleep towards a deadline the wait cannot meet (e.g. the
                # daily token limit, where Groq asks for minutes).
                raise RuntimeError(f"Every Groq key is rate limited; the earliest retry is in {pause:.0f} s")
            sleep(pause)

    def select(
        self, question: str, evidence: list[RetrievedChunk], timings: dict[str, float],
        *, question_parts: list[str] | None = None,
    ) -> tuple[str, list[Citation], dict[str, int]]:
        data: dict[str, object] = {
            "question": question,
            "passages": [
                {"chunk_id": chunk.citation.chunk_id, "title": chunk.citation.title,
                 "version": chunk.citation.version, "text": chunk.text}
                for chunk in evidence
            ],
        }
        prompt = SYSTEM_PROMPT
        if question_parts:
            data["question_parts"] = [
                {"part": index, "question": part} for index, part in enumerate(question_parts, start=1)
            ]
            prompt += _MULTIPART_INSTRUCTION
        payload = json.dumps(data, ensure_ascii=False)
        correction = ""
        usage: dict[str, int] = {}
        for _ in range(2):
            start = perf_counter()
            try:
                response = self._invoke([("system", prompt + correction), ("human", payload)])
            finally:
                timings["llm"] = timings.get("llm", 0.0) + (perf_counter() - start) * 1000
            for key, value in (getattr(response["raw"], "usage_metadata", None) or {}).items():
                if isinstance(value, int):
                    usage[key] = usage.get(key, 0) + value
            start = perf_counter()
            try:
                selection = EvidenceSelection.model_validate(response["parsed"])
                return selection.status, _citations(selection, evidence, len(question_parts or [])), usage
            except ValueError as exc:
                reason = str(exc).splitlines()[0][:200]
                logger.warning("Rejected model selection: %s", reason)
                correction = (
                    f" Your previous answer was rejected: {reason}. Return valid JSON using the "
                    "required schema and copy each selected quote exactly from its chunk's text."
                )
            finally:
                timings["citation_validation"] = timings.get("citation_validation", 0.0) + (perf_counter() - start) * 1000
        return "insufficient_evidence", [], usage
