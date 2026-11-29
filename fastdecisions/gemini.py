"""Google Gemini Decisions API adapter built on `fastspec.OpenAPIClient`.

Loads the bundled offline spec (`fastdecisions/specs/gemini.json`) for `POST /v1beta/decisions` and registers `gemini_provider` (`GEMINI_API_KEY`, default model `gemini-decision-1`). `prep_gemini_input` lowers `Msg` histories and nested JSON via `lower_state` into structured JSON while lifting `InputImage`, `InputAudio`, `InputVideo`, and `InputFile` parts (data URLs or HTTP/HTTPS URIs) into Interactions API blocks with optional `resolution`.

Translates `noul` `true`/`false` criteria to `true_description`/`false_description` and raises `NotImplementedError` on `box` questions. Responses omitting `model` fall back to `gemini-decision-1`, answers are checked and reordered to match `questions`, and HTTP 200 responses with `prompt_feedback.block_reason` raise a non-retryable `APIError`.
"""
# - order: 4
# - title: Google Gemini

__all__ = ['gemini_spec', 'gemini_provider', 'prep_gemini_input']

from fastcore.utils import *
from fasttransport.errors import APIError
from aidialog.msg_parts import Media, InputImage, InputAudio, InputVideo, InputFile, data_url, url_mime
from .utils import Provider, Usage, load_bundled_spec, model_aliases, register_provider
from .types import Decision, check_answers, gem_dec, lower_state, norm_answer, norm_question, score_criteria_list

gemini_spec = load_bundled_spec('gemini')
model_aliases.update(dict(gemini=gem_dec, gem_dec=gem_dec))

_MEDIA_TYPES = {InputImage: 'image', InputAudio: 'audio', InputVideo: 'video', InputFile: 'document'}
_RES_TYPES = {'image', 'video', 'document'}

def _media_block(
    p:Media, # `InputImage`, `InputAudio`, `InputVideo`, or `InputFile`
    resolution:str=None, # Optional Gemini `MediaResolution` ('low', 'medium', 'high', 'ultra_high')
) -> dict:
    "Convert an `aidialog.msg_parts.Media` part into a Gemini Decisions content block."
    mtype = _MEDIA_TYPES.get(type(p))
    if not mtype: raise ValueError(f'Unsupported media type: {type(p).__name__}')
    if not p.text: raise ValueError(f'{type(p).__name__} has empty `text`')
    blk = dict(type=mtype)
    if parsed := data_url(p.text):
        mime, b64 = parsed
        blk['data'],blk['mime_type'] = b64,(p.mime or mime)
    elif p.text.startswith(('http://', 'https://')):
        blk['uri'] = p.text
        if mime := (p.mime or url_mime(p.text, default=None)): blk['mime_type'] = mime
    else: raise ValueError(f'Unsupported {type(p).__name__} source (expected data URL or HTTP/HTTPS URI): {p.text[:60]!r}')
    if resolution and mtype in _RES_TYPES: blk['resolution'] = resolution
    if isinstance(p, InputVideo) and any(getattr(p, k, None) is not None for k in ('start', 'end', 'fps')):
        proc = dict(type='static')
        if p.start is not None: proc['start_offset'] = f'{p.start}s'
        if p.end is not None: proc['end_offset'] = f'{p.end}s'
        if p.fps is not None: proc['fps'] = p.fps
        blk['processing'] = proc
    return blk

def prep_gemini_input(
    state, # String, JSON dict/list (may contain nested `Msg`/`Part`), `Msg`, `list[Msg]`, `Media`, or mixed list
    resolution:str=None, # Optional `MediaResolution` applied to visual/document blocks
):
    "Convert Jev-canonical `state` into a Gemini Decisions `input` string or Interactions block list."
    if isinstance(state, str):
        if not state: raise ValueError('Gemini Decisions requires non-empty `state`')
        return state
    media_blocks = []
    def _on_media(p:Media):
        media_blocks.append(_media_block(p, resolution=resolution))
        return UNSET
    low = lower_state(state, on_media=_on_media)
    empty = low is UNSET or (isinstance(low, (str, list, dict)) and not low)
    txt = '' if empty else (low if isinstance(low, str) else dumps(low))
    if not txt and not media_blocks: raise ValueError('Prepared Gemini input is empty (for example a thinking-only message)')
    if not media_blocks: return txt
    return ([dict(type='text', text=txt)] if txt else []) + media_blocks

def _as_str(v) -> str: return v if isinstance(v, str) else dumps(v)

def _gemini_question(q:dict) -> dict:
    q = norm_question(q)
    t = q['type']
    if t == 'box': raise NotImplementedError("Gemini Decisions does not support 'box' questions")
    if q.get('instructions') is None: raise ValueError("Gemini Decisions requires 'instructions' on every question")
    q['instructions'] = _as_str(q['instructions'])
    if t == 'noul' and q.get('criteria'):
        c, gc = q['criteria'], {}
        if (tv := c.get('true')) is not None: gc['true_description'] = _as_str(tv)
        if (fv := c.get('false')) is not None: gc['false_description'] = _as_str(fv)
        if gc: q['criteria'] = gc
        else: q.pop('criteria', None)
    elif t == 'choice': q['criteria'] = {str(k): ('' if v is None else _as_str(v)) for k, v in q['criteria'].items()}
    elif t == 'score': q['criteria'] = [_as_str(v) for v in score_criteria_list(q['criteria'])]
    return q

def _mk_payload(
    state, # String, JSON dict/list, `Msg`, `list[Msg]`, or `Media`
    questions:dict, # `{name: question_dict}` mapping
    model:str=gem_dec, # Gemini decision model name
    resolution:str=None, # Optional `MediaResolution` for visual/document inputs
    **kwargs, # Ignored options belonging to other providers
) -> dict:
    "Build a Gemini `POST /v1beta/decisions` request payload from canonical inputs."
    if not questions: raise ValueError('`questions` must be a non-empty mapping')
    return dict(model=model, input=prep_gemini_input(state, resolution=resolution),
        questions={k: _gemini_question(v) for k, v in questions.items()})

def _norm_usage(resp:dict) -> Usage:
    u = obj2dict(resp.get('usage') or {})
    inp, out = int(u.get('total_input_tokens', 0) or 0), int(u.get('total_output_tokens', 0) or 0)
    tot, cached, thought = int(u.get('total_tokens', inp + out) or (inp + out)), int(u.get('total_cached_tokens', 0) or 0), int(u.get('total_thought_tokens', 0) or 0)
    return Usage(prompt_tokens=inp, completion_tokens=out, total_tokens=tot, cached_tokens=cached, reasoning_tokens=thought, raw=u)

def _norm_response(
    resp, # Raw response returned by `cli.decisions.evaluate`
    model:str=None, # Model name used for the request (Gemini omits `model` in responses)
    questions:dict=None, # Original canonical questions dict (verified for completeness and key order)
) -> Decision:
    "Convert a raw Gemini Decisions response into a canonical `Decision`, raising `APIError` on `prompt_feedback` blocks."
    d = obj2dict(resp)
    pf = d.get('prompt_feedback') or {}
    if reason := pf.get('block_reason'):
        msg = pf.get('block_reason_message') or f'Gemini Decisions blocked the prompt: {reason}'
        raise APIError(msg, provider='gemini', model=model or gem_dec, endpoint='/v1beta/decisions',
            status_code=200, error_type='prompt_blocked', code=reason, retryable=False, raw=d)
    ans = check_answers({k: norm_answer(v) for k, v in (d.get('answers') or {}).items()}, questions)
    return Decision(model=d.get('model') or model or gem_dec, answers=ans, usage=_norm_usage(d), api_name='gemini', raw=d)

gemini_provider = register_provider(Provider('gemini', gemini_spec, 'GEMINI_API_KEY', 'x-goog-api-key',
    'decisions.evaluate', _mk_payload, norm_response=_norm_response, default_model=gem_dec, opt_keys=('resolution',)))
