"""Unified async and sync Python client for decision models across TypeSafe Jev, Google Gemini, and OpenAI.

Pass shared evidence (text, JSON, `aidialog.msg_parts.Msg` histories, or media) alongside canonical `noul`, `choice`, `score`, or `box` questions via `adecide`, `decide`, or `Decider`, and swap providers with `model=`. Each adapter runs on `fastspec.OpenAPIClient` with offline bundled specs.
"""
# - title: Top-level API

__version__ = "0.0.4"

from fasttransport.errors import APIError
from .core import adecide, decide, Decider
from .types import noul, choice, score, box, jev, gem_dec, luna
from .types import Decision, NoulAnswer, ChoiceAnswer, ScoreAnswer, BoxAnswer, RefusalAnswer
from .utils import Usage, Provider, providers, register_provider, ContextWindowExceededError

__all__ = ['adecide', 'decide', 'Decider', 'noul', 'choice', 'score', 'box', 'jev', 'gem_dec', 'luna', 'Decision',
    'NoulAnswer', 'ChoiceAnswer', 'ScoreAnswer', 'BoxAnswer', 'RefusalAnswer', 'Usage', 'Provider', 'providers',
    'register_provider', 'APIError', 'ContextWindowExceededError']
