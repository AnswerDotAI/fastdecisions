"""Unified async Python client for decision models (Jev, Gemini, OpenAI)

`fastdecisions` provides a single Jev-style async interface for decision models across TypeSafe Jev (`jev-1.14.0`), Google Gemini (`gemini-decision-1`), and OpenAI (`gpt-6-luna`). Pass shared evidence—text, JSON, `aidialog.msg_parts.Msg` chat histories, or media—alongside batched `noul` (yes/no probability), `choice` (classification), `score` (rubric rating), or `box` (bounding box) questions, and swap providers with a single `model=` argument. Each provider adapter runs on `fastspec.OpenAPIClient` with offline bundled specs."""

__version__ = "0.0.2"

from fasttransport.errors import APIError
from .core import adecide, decide, Decider
from .types import (noul, choice, score, box, jev, gem_dec, luna,
    Decision, NoulAnswer, ChoiceAnswer, ScoreAnswer, BoxAnswer, RefusalAnswer)
from .utils import Usage, Provider, providers, register_provider, ContextWindowExceededError
