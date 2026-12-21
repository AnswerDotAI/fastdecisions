"""Shared provider registry, client construction, token usage, pricing metadata, retries, image resizing, and offline spec loaders.

`Provider` and `mk_provider_client` construct async `fastspec.OpenAPIClient` instances with `retries=0` and `follow_redirects=False` so `_retry_call` is the sole retry layer and redirects never forward auth headers. Custom `base_url` overrides skip `provider.env` unless explicit credentials are passed.

Built-in per-token pricing and context limits live in `model_info` with no external downloads; extend or override rates locally with `register_model_info`, and compute tiered USD cost with `calc_cost`. `_classify_error` upgrades context-limit `APIError` failures to non-retryable `ContextWindowExceededError`.
"""
# - order: 6
# - title: Utilities

__all__ = ['providers', 'provider_aliases', 'model_aliases', 'model_info', 'defaults', 'Usage', 'Provider', 'norm_provider_name',
           'register_provider', 'mk_provider_client', 'get_api_key', 'split_vendor', 'resolve_model', 'resize_b64',
           'infer_api_name', 'register_model_info', 'get_model_info', 'price_tier', 'tier_rate', 'calc_cost',
           'ContextWindowExceededError', 'load_spec', 'load_bundled_spec']

import asyncio, base64, io
from dataclasses import replace
from importlib.resources import files
from operator import attrgetter
from pprint import pformat
from types import SimpleNamespace
from PIL import Image as PImg
from fastcore.utils import *
from fasttransport.core import AsyncTransport
from fasttransport.errors import APIError
from fastspec.oapi import OpenAPIClient
from fastspec.spec import SpecParser

class Usage(BasicRepr):
    "Normalized token usage across decision providers."
    def __init__(
        self,
        prompt_tokens:int=0, # Input token count
        completion_tokens:int=0, # Output token count (usually 0 for decision models)
        total_tokens:int=0, # Total token count
        cached_tokens:int=0, # Input tokens served from cache
        cache_creation_tokens:int=0, # Input tokens written to cache
        reasoning_tokens:int=0, # Reasoning tokens if reported
        raw:dict=None, # Original provider usage dict
    ):
        if raw is None: raw = {}
        store_attr()
    def __eq__(self, o): return type(o) is type(self) and self.__dict__ == o.__dict__
    def __add__(self, o:'Usage'):
        "Sum token counts across two `Usage` records, keeping the right-hand `raw`."
        flds = 'prompt_tokens completion_tokens total_tokens cached_tokens cache_creation_tokens reasoning_tokens'.split()
        return Usage(**{k: getattr(self, k) + getattr(o, k) for k in flds}, raw=o.raw)

    def _repr_markdown_(self):
        parts = [f'{self.prompt_tokens} in', f'{self.completion_tokens} out']
        if self.cached_tokens: parts.append(f'{self.cached_tokens} cached')
        if self.cache_creation_tokens: parts.append(f'{self.cache_creation_tokens} cache-write')
        return f"`Usage({', '.join(parts)}; {self.total_tokens} total)`"

class Provider(BasicRepr):
    "Declarative provider definition bundling spec, auth, payload translation, response normalization, and default model."
    def __init__(
        self,
        name:str, # Canonical provider name, e.g. 'jev', 'gemini', 'openai'
        spec:SpecParser, # Parsed `fastspec` specification
        env:str, # Environment variable holding the default API key
        auth, # `'bearer'`, a header name (e.g. `'x-goog-api-key'`), or callable `(api_key, oauth_token) -> dict`
        op:str, # Dotted `OpenAPIClient` operation path, e.g. `'systemone.evaluate'` or `'decisions.evaluate'`
        mk_payload, # Callable `(state, questions, model=..., **kwargs) -> dict`
        req_hdrs=None, # Optional callable `(body, headers=None, **kwargs) -> dict`
        norm_response=None, # Callable `(resp, model=None, questions=None) -> Decision`
        default_model:str=None, # Default model used when `decide()`/`adecide()` omits `model`
        opt_keys=(), # Provider-specific kwarg names accepted by `mk_payload` or `req_hdrs`
        base_url:str=None, # Default base URL; defaults to `spec.base_url`
    ):
        opt_keys = frozenset(opt_keys)
        base_url = base_url or (spec.base_url if spec else None)
        store_attr()

    def op_fn(self, cli:OpenAPIClient):
        "Return the bound `OpenAPIClient` operation callable named by `self.op`."
        return attrgetter(self.op)(cli)

providers = {}
provider_aliases = {'typesafe': 'jev'}

def norm_provider_name(name:str|None) -> str|None:
    "Map provider aliases (such as `'typesafe'`) to their canonical provider name."
    return provider_aliases.get(name, name)

def register_provider(p:Provider) -> Provider:
    "Register `p` in `providers` under `p.name` and return it."
    providers[p.name] = p
    return p

def _auth_hdrs(auth, api_key:str, oauth_token:str) -> dict:
    if callable(auth): return auth(api_key, oauth_token)
    if oauth_token: return {'Authorization': f'Bearer {oauth_token}'}
    if not api_key: return {}
    if auth == 'bearer': return {'Authorization': f'Bearer {api_key}'}
    return {auth: api_key}

def mk_provider_client(
    provider:Provider|str, # Registered provider name or `Provider` instance
    api_key:str=None, # Explicit API key; reads `provider.env` only when using the default `base_url`
    oauth_token:str=None, # Optional OAuth bearer token (mutually exclusive with `api_key`)
    base_url:str=None, # Optional base URL override (never sends built-in env keys without explicit creds)
    xtra_hdrs:dict=None, # Additional headers merged onto every request
    timeout:float=60.0, # Request timeout in seconds
) -> OpenAPIClient:
    "Build an async `fastspec.OpenAPIClient` for `provider` with `retries=0` and `follow_redirects=False`."
    if api_key and oauth_token: raise ValueError('Pass `api_key` or `oauth_token`, not both')
    p = providers[norm_provider_name(provider)] if isinstance(provider, str) else provider
    custom_url = bool(base_url and base_url.rstrip('/') != (p.base_url or '').rstrip('/'))
    if not oauth_token and not api_key and not custom_url: api_key = get_api_key(None, p.env)
    hdrs = merge(_auth_hdrs(p.auth, api_key, oauth_token), ifnone(xtra_hdrs, {}))
    tr = AsyncTransport(base_headers=hdrs, timeout=timeout, retries=0, follow_redirects=False)
    return OpenAPIClient(p.spec, transport=tr, base_url=base_url or p.base_url)

def get_api_key(
    api_key:str|None, # Explicit key override, or None to read from the environment
    env_var:str, # Environment variable name holding the provider key
) -> str:
    "Return `api_key` or read `env_var`, raising `ValueError` if neither is set."
    key = api_key or os.getenv(env_var)
    if not key: raise ValueError(f"Missing API key: set environment variable '{env_var}' or pass `api_key`")
    return key

def split_vendor(model:str):
    "Split `'vendor/model'` into `(provider, model)` with aliases normalized, or `(None, model)` when unprefixed."
    if not model or '/' not in model: return None, model
    v, m = model.split('/', 1)
    return norm_provider_name(v), m

model_aliases = {}

def resolve_model(
    model:str, # Bare model name, alias, or `'vendor/alias'`
    aliases:dict=None, # Alias map; defaults to `model_aliases`
) -> str:
    "Expand a short model alias while preserving any `'vendor/'` prefix."
    amap = model_aliases if aliases is None else aliases
    if not model: return model
    if model in amap: return amap[model]
    v,m = split_vendor(model)
    return f'{v}/{amap[m]}' if v and m in amap else model

def resize_b64(
    b64:str, # Base64-encoded image payload
    max_sz:int, # Maximum allowed long-edge dimension in pixels
) -> str:
    "Downscale a base64 image so its longest edge is at most `max_sz`, preserving aspect ratio."
    return _resize_b64(b64, max_sz)[1]

def _resize_b64(b64, max_sz):
    img = PImg.open(io.BytesIO(base64.b64decode(b64)))
    fmt = (img.format or 'PNG').upper()
    if fmt == 'JPG': fmt = 'JPEG'
    if max(img.size) > max_sz:
        img.thumbnail((max_sz, max_sz), PImg.Resampling.LANCZOS)
        b64 = base64.b64encode(img_bytes(img, fmt=fmt)).decode()
    return fmt.lower(), b64

_jev_meta = dict(input_cost_per_token=4.2e-8, output_cost_per_token=0.0, max_input_tokens=65536)

model_info = {**{('jev', m): _jev_meta for m in ('jev-1.14.0', 'jev-1.13.0', 'jev-latest', 'jev-preview')},
    ('gemini', 'gemini-decision-1'): dict(input_cost_per_token=1e-7, output_cost_per_token=0.0,
        cache_read_input_token_cost=1e-7, max_input_tokens=262144),
    ('openai', 'gpt-6-luna'): dict(input_cost_per_token=1e-7, output_cost_per_token=0.0,
        cache_read_input_token_cost=1e-8, cache_creation_input_token_cost=1.25e-7,
        input_cost_per_token_above_272k_tokens=2e-7, output_cost_per_token_above_272k_tokens=0.0,
        cache_read_input_token_cost_above_272k_tokens=2e-8, cache_creation_input_token_cost_above_272k_tokens=2.5e-7,
        max_input_tokens=922000)}

def infer_api_name(model:str):
    "Infer the canonical API name (`'jev'`, `'gemini'`, or `'openai'`) from `model`."
    if not model: return None
    v, m = split_vendor(model)
    if v in ('jev', 'gemini', 'openai'): return v
    m = m.lower()
    if 'jev' in m: return 'jev'
    if 'gemini' in m: return 'gemini'
    if 'gpt' in m or 'luna' in m: return 'openai'

def register_model_info(
    model:str, # Model identifier, e.g. 'jev-1.14.0'
    provider:str=None, # Provider name; inferred from `model` when omitted
    **info, # Pricing and context metadata fields to set or override
):
    "Register or override built-in metadata for `(provider, model)`."
    provider = norm_provider_name(ifnone(provider, infer_api_name(model)))
    model_info[provider, model] = {**model_info.get((provider, model), {}), **info}

def get_model_info(
    model:str, # Model identifier, e.g. 'jev-1.14.0', 'gemini-decision-1', 'gpt-6-luna'
    provider:str=None, # Optional provider override; inferred from `model` when omitted
):
    "Return built-in metadata for `(provider, model)`, or an empty `AttrDict` when unknown."
    if not model: return dict2obj({})
    v, m = split_vendor(resolve_model(model))
    if v == 'models': v = None
    provider = norm_provider_name(ifnone(provider, v or infer_api_name(m)))
    return dict2obj(dict(model_info.get((provider, m), {})))

def price_tier(meta:dict, n_tokens:int) -> str:
    "Return the `_above_<N>k_tokens` tier suffix applying to `n_tokens`, or `''`."
    m = first(o for k in meta if (o := re.match(r'input_cost_per_token(_above_(\d+)k_tokens)$', k)))
    return m[1] if m and n_tokens > int(m[2]) * 1000 else ''

def tier_rate(
    meta:dict, # Model metadata dict from `get_model_info`
    key:str, # Base cost key, e.g. 'input_cost_per_token'
    tier:str='', # Context-tier suffix from `price_tier`, e.g. '_above_272k_tokens'
    default:float=0, # Fallback rate when neither tiered nor base `key` is present
) -> float:
    "Look up `key` at `tier`, falling back to the untiered `key`, then `default`."
    for k in (f'{key}{tier}', key):
        if (v := meta.get(k)) is not None: return v
    return default

def calc_cost(
    usage:Usage, # Normalized token usage
    meta:dict, # Model pricing metadata from `get_model_info`
) -> float:
    "Compute USD cost from `usage` and `meta` across tiered uncached, cached, cache-write, and output rates."
    if not usage or not meta: return 0.0
    tier = price_tier(meta, usage.prompt_tokens)
    inp = tier_rate(meta, 'input_cost_per_token', tier)
    uncached = max(0, usage.prompt_tokens - usage.cached_tokens - usage.cache_creation_tokens)
    c_read = tier_rate(meta, 'cache_read_input_token_cost', tier, inp)
    c_write = tier_rate(meta, 'cache_creation_input_token_cost', tier, inp)
    out = tier_rate(meta, 'output_cost_per_token', tier)
    return uncached * inp + usage.cached_tokens * c_read + usage.cache_creation_tokens * c_write + usage.completion_tokens * out

class ContextWindowExceededError(APIError):
    "Raised when a provider rejects a request for exceeding its token limit."

_CTX_PHRASES = ('exceed context limit', 'maximum context length', 'maximum context limit', "longer than the model's context length",
    'input tokens exceed the configured limit', 'exceeds the maximum number of tokens allowed',
    'prompt is too long', 'exceeds the context window', 'max_tokens_exceeded')

def _is_ctx_exceeded(code, msg):
    m = (msg or '').lower()
    if any(x in m for x in ('string_above_max_length', "invalid 'user'")): return False
    if str(code or '').lower() in ('context_length_exceeded', 'max_tokens_exceeded'): return True
    return any(s in m for s in _CTX_PHRASES)

def _classify_error(exc:Exception) -> Exception:
    "Upgrade `APIError` to `ContextWindowExceededError` when it matches a context-limit failure."
    if not isinstance(exc, APIError): return exc
    if _is_ctx_exceeded(exc.code, exc.message):
        return ContextWindowExceededError(exc.message, provider=exc.provider, model=exc.model,
            endpoint=exc.endpoint, status_code=exc.status_code, error_type=exc.error_type,
            code=exc.code, request_id=exc.request_id, retryable=exc.retryable, raw=exc.raw, response=exc.response)
    return exc

async def _retry_call(
    f, # Zero-argument async callable to execute
    retries:int=2, # Maximum retry attempts after the initial call
    retry_delay:float=0.5, # Initial backoff delay in seconds, doubled per retry
    classify=_classify_error, # Optional hook mapping `APIError` to a subclass before checking `retryable`
):
    "Await `f()`, retrying retryable `APIError`s with exponential backoff."
    if retries < 0: raise ValueError(f"`retries` must be >= 0, got {retries}")
    for n in range(retries + 1):
        try: return await f()
        except APIError as e:
            e = classify(e)
            if not e.retryable or n == retries: raise e
            await asyncio.sleep(retry_delay * 2**n)

defaults = SimpleNamespace(debug_mode=False)

def _debug_print(model, api_name, payload, url=''):
    "Pretty-print request metadata and payload when `defaults.debug_mode` is enabled."
    print('━'*60)
    print(f"fastdecisions debug  model={model} api={api_name} url={url}")
    print('─'*60)
    print(pformat(payload, width=120, sort_dicts=False))
    print('━'*60)

def load_spec(spec_dict:dict) -> SpecParser:
    "Construct a `SpecParser` offline from a distilled `to_dict()` specification."
    return SpecParser.from_dict(spec_dict)

def load_bundled_spec(name:str) -> SpecParser:
    "Load a bundled distilled spec from `fastdecisions/specs/{name}.json` offline."
    return load_spec(loads((files('fastdecisions')/'specs'/f'{name}.json').read_text()))

def _spec_from_openapi(
    raw_spec:dict, # Parsed OpenAPI JSON/YAML dictionary
    rename:dict=None, # Optional `{generated_op_name: clean_name}` mapping
    group_func=None, # Optional custom op grouping callable passed to `SpecParser.from_openapi`
) -> SpecParser:
    "Parse a raw OpenAPI dict into a `SpecParser`, renaming verbose operation IDs if given."
    sp = SpecParser.from_openapi(dict2obj(raw_spec), group_func=group_func)
    if not rename: return sp
    return SpecParser(sp.base_url, [replace(o, name=rename.get(o.name, o.name)) for o in sp.ops])
