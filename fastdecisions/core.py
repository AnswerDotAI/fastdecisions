"""Unified async and sync decision evaluation across TypeSafe Jev, Google Gemini, and OpenAI.

Use `adecide` (async) or `decide` (sync via `fastcore.utils.run_sync`, safe in both scripts and notebooks) for single evaluations, and `Decider` to bind reusable `questions`, `model`, and default options with cumulative token `usage`, USD `cost`, and concurrent `.batch(...)` evaluation.

Provider routing accepts a bare model ID, a short alias, a `'provider/model'` prefix (`'typesafe/'` maps to `'jev'`), or an explicit `api_name` (selecting that provider's `default_model` when `model` is omitted). Unknown keyword arguments raise `TypeError`, while recognized options belonging to another provider are ignored for portability. Passing a custom `base_url` without explicit `api_key` or `oauth_token` sends no authentication headers.
"""
# - order: 1
# - title: Core API

__all__ = ['vendor_doms', 'resolve_provider', 'mk_client', 'adecide', 'decide', 'Decider']

import asyncio, httpx2
from fastcore.utils import *
from fastcore.meta import *
from aidialog.msg_parts import Msg, Part
from .utils import (Provider, providers, norm_provider_name, mk_provider_client, split_vendor,
    resolve_model, infer_api_name, _classify_error, _retry_call, defaults, _debug_print, Usage)
from .types import Decision, noul, norm_question, jev, _QUESTION_TYPES
from .typesafe import jev_provider
from .gemini import gemini_provider
from .openai import openai_provider

_default_providers = (jev_provider, gemini_provider, openai_provider)
vendor_doms = tuple(dict.fromkeys(httpx2.URL(p.base_url).host for p in _default_providers if p.base_url))

def resolve_provider(
    model:str=None, # Bare model id, short alias, or `'provider/model'` (defaults to `api_name`'s default model or `jev`)
    api_name:str=None, # Explicit registered provider name (accepts aliases like `'typesafe'` -> `'jev'`)
    default:str=None, # Fallback provider name when `model` cannot be auto-inferred
) -> tuple[Provider, str]:
    "Resolve `(Provider, model_id)` from aliases, `'provider/'` prefixes, or explicit `api_name`."
    explicit = norm_provider_name(api_name)
    if explicit and explicit not in providers: raise ValueError(f"Unknown provider {explicit!r}; registered: {', '.join(providers)}")
    if model is None:
        if explicit:
            p = providers[explicit]
            if not p.default_model: raise ValueError(f"Provider {explicit!r} has no default model; pass `model`")
            return p, p.default_model
        model = jev
    model = resolve_model(model)
    v, m = split_vendor(model)
    prefix = v if v in providers else None
    if prefix: model = resolve_model(m)
    name = explicit or prefix or infer_api_name(model) or default
    if not name: raise ValueError(f"Model {model!r} cannot be auto-resolved; pass `api_name` ({', '.join(providers)}) or prefix with `'provider/'`")
    if name not in providers: raise ValueError(f"Unknown provider {name!r}; registered: {', '.join(providers)}")
    return providers[name], model

def mk_client(
    model:str=None, # Model name, alias, or `'provider/model'` (defaults to `api_name`'s default model or `jev`)
    api_name:str=None, # Explicit registered provider name (accepts aliases like `'typesafe'` -> `'jev'`)
    api_key:str=None, # Explicit API key; reads `provider.env` only on the default `base_url`
    oauth_token:str=None, # Optional OAuth bearer token (mutually exclusive with `api_key`)
    base_url:str=None, # Optional endpoint base URL override (never sends env keys without explicit creds)
    xtra_hdrs:dict=None, # Extra default headers merged onto every request
    timeout:float=60.0, # Request timeout in seconds
) -> tuple:
    "Build `(OpenAPIClient, Provider, model_id)` for `model` with `retries=0` and `follow_redirects=False`."
    p, model = resolve_provider(model, api_name=api_name, default='jev' if base_url else None)
    cli = mk_provider_client(p, api_key=api_key, oauth_token=oauth_token, base_url=base_url, xtra_hdrs=xtra_hdrs, timeout=timeout)
    return cli, p, model

def _norm_questions(questions) -> dict:
    "Normalize a questions dict, single question dict, or bare string into `{name: question_dict}`."
    if isinstance(questions, str): return dict(answer=noul(questions))
    if not isinstance(questions, dict) or not questions:
        raise ValueError('`questions` must be a non-empty dict, a question dict, or a string')
    if isinstance(questions.get('type'), str) and questions['type'] in _QUESTION_TYPES: return dict(answer=norm_question(questions))
    return {k: norm_question(v) for k, v in questions.items()}

def _check_opts(kwargs:dict):
    known = {k for p in providers.values() for k in p.opt_keys}
    if bad := sorted(set(kwargs) - known): raise TypeError(f"Unexpected keyword argument(s): {', '.join(bad)}")

async def adecide(
    state, # Text, JSON dict/list, `Msg`, `list[Msg]`, or `aidialog.msg_parts` media
    questions, # `{name: question}` dict (strings = `noul`), or a single question/string (under `'answer'`)
    model:str=None, # Model name, alias, or `'provider/model'` (defaults to `api_name`'s default model or `jev`)
    api_name:str=None, # Explicit registered provider name overriding model inference (accepts `'typesafe'` -> `'jev'`)
    api_key:str=None, # Explicit API key overriding environment variable
    oauth_token:str=None, # Explicit OAuth bearer token (mutually exclusive with `api_key`)
    base_url:str=None, # Override provider base URL (skips env keys unless credentials are passed)
    xtra_body:dict=None, # Extra raw JSON fields merged into the request body
    xtra_hdrs:dict=None, # Extra HTTP headers merged onto the request
    retries:int=2, # Max retries on retryable `APIError`s
    retry_delay:float=0.5, # Initial exponential backoff delay in seconds
    timeout:float=60.0, # Request timeout in seconds
    **kwargs, # Provider options (`long_context`, `resolution`, `detail`, `prompt_cache_key`, etc.)
) -> Decision:
    "Evaluate canonical decision `questions` against `state` using Jev, Gemini, or OpenAI."
    _check_opts(kwargs)
    cli, p, model = mk_client(model=model, api_name=api_name,
        api_key=api_key, oauth_token=oauth_token, base_url=base_url, timeout=timeout)
    qs = _norm_questions(questions)
    body = p.mk_payload(state, qs, model=model, **kwargs)
    headers = p.req_hdrs(body, headers=xtra_hdrs, **kwargs) if p.req_hdrs else (dict(xtra_hdrs) if xtra_hdrs else {})
    op = p.op_fn(cli)
    if defaults.debug_mode: _debug_print(model, p.name, body, op.base_url)
    resp = await _retry_call(lambda: op(**body, headers_=headers, body_=xtra_body or {}),
        retries=retries, retry_delay=retry_delay, classify=_classify_error)
    return p.norm_response(resp, model=model, questions=qs)

@delegates(adecide, keep=True)
def decide(
    state, # Text, JSON dict/list, `Msg`, `list[Msg]`, or `aidialog.msg_parts` media
    questions, # `{name: question}` dict (strings = `noul`), or a single question/string
    model:str=None, # Model name, alias, or `'provider/model'` (defaults to `api_name`'s default model or `jev`)
    **kwargs,
) -> Decision:
    "Synchronous wrapper around `adecide` via `run_sync` (works in both scripts and notebooks)."
    return run_sync(adecide(state, questions, model=model, **kwargs))

class Decider:
    "Reusable decision evaluator bound to a fixed question set and model, tracking cumulative usage and cost."
    def __init__(
        self,
        questions, # `{name: question}` dict (strings = `noul`), or single question/string
        model:str=None, # Model name, alias, or `'provider/model'` (defaults to `api_name`'s default model or `jev`)
        **kwargs, # Default kwargs forwarded to `adecide` (e.g. `resolution`, `long_context`, `prompt_cache_key`)
    ):
        self.questions = _norm_questions(questions)
        self.model = model if model is not None or kwargs.get('api_name') else jev
        self.kwargs = kwargs
        self.usage,self.cost,self.last = Usage(),0.0,None

    def __repr__(self):
        qs = list(self.questions)
        q_str = ', '.join(qs[:4]) + (f', ... (+{len(qs)-4})' if len(qs) > 4 else '')
        api = norm_provider_name(self.kwargs.get('api_name'))
        m = self.model or (providers[api].default_model if api in providers else api) or jev
        return f"Decider(model={m!r}, questions=[{q_str}], cost=${self.cost:.6f})"

    async def __call__(
        self,
        state, # Text, JSON dict/list, `Msg`, `list[Msg]`, or media
        **kwargs, # Per-call overrides merged over `self.kwargs`
    ) -> Decision:
        "Evaluate `self.questions` against `state`, updating cumulative `usage`, `cost`, and `last`."
        dec = await adecide(state, self.questions, model=self.model, **(self.kwargs | kwargs))
        self.last = dec
        self.usage = self.usage + dec.usage
        self.cost += dec.cost
        return dec

    async def batch(
        self,
        states, # Sequence of states (or a single state) to evaluate concurrently
        max_concurrency:int=8, # Maximum in-flight requests (must be >= 1)
        return_exceptions:bool=False, # Return exceptions inline instead of cancelling and raising?
        **kwargs, # Per-batch overrides forwarded to `adecide`
    ) -> list:
        "Evaluate `self.questions` across `states` concurrently, preserving input order."
        if max_concurrency < 1: raise ValueError('`max_concurrency` must be >= 1')
        items = [states] if isinstance(states, (str, bytes, dict, Msg, Part)) else listify(states)
        sem, failed = asyncio.Semaphore(max_concurrency), False
        async def _one(st):
            nonlocal failed
            async with sem:
                if failed and not return_exceptions: raise asyncio.CancelledError
                try: return await self(st, **kwargs)
                except BaseException:
                    failed = True
                    raise
        tasks = [asyncio.create_task(_one(st)) for st in items]
        if return_exceptions: return await asyncio.gather(*tasks, return_exceptions=True)
        try: return await asyncio.gather(*tasks)
        except BaseException:
            for t in tasks:
                if not t.done(): t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
