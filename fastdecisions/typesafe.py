"""TypeSafe Jev System One adapter built on `fastspec.OpenAPIClient`.

Loads the bundled offline spec (`fastdecisions/specs/jev.json`) for `POST /v1/systemone` and registers `jev_provider` (`TYPESAFE_API_KEY`, default model `jev-1.14.0`). `prep_jev_state` lowers `Msg` histories and lifts PNG or JPEG `InputImage` parts (280 to 1568 px, auto-resized) into a content-hashed `assets` map; non-image media raise `ValueError`.

Requests automatically attach `TypeSafe-Danger-Zone-Images: true` when `assets` or a `box` question is present, and `TypeSafe-Danger-Zone-Long-Context: true` when `long_context=True` (raising the context limit from 64k to 262k tokens). Jev is the only provider supporting `box` questions.
"""
# - order: 3
# - title: TypeSafe Jev

__all__ = ['jev_spec', 'jev_provider', 'prep_jev_state']

import base64, hashlib, httpx2
from fastcore.utils import *
from aidialog.msg_parts import Media, InputImage, data_url, url_mime
from .utils import Provider, Usage, load_bundled_spec, model_aliases, register_provider, resize_b64
from .types import Decision, check_answers, jev, lower_state, norm_answer, norm_question, score_criteria_list

jev_spec = load_bundled_spec('jev')
model_aliases.update(dict(jev=jev, jev_latest='jev-latest', jev_preview='jev-preview', jev114=jev, jev113='jev-1.13.0'))

def _img_bytes_fmt(img:InputImage, max_sz:int=1568) -> tuple[str, str]:
    "Extract `(fmt, b64)` from an `InputImage`, fetching HTTPS URLs and resizing past `max_sz`."
    if not img.text: raise ValueError('InputImage has empty `text`')
    if parsed := data_url(img.text): mime, b64 = parsed
    elif img.text.startswith(('http://', 'https://')):
        r = httpx2.get(img.text, follow_redirects=True)
        r.raise_for_status()
        mime = (r.headers.get('content-type', '').split(';')[0].strip() or img.mime or url_mime(img.text))
        b64 = base64.b64encode(r.content).decode()
    else: raise ValueError(f"Unsupported InputImage source: {img.text[:60]!r}")
    b64 = resize_b64(b64, max_sz)
    raw = base64.b64decode(b64)
    fmt = (detect_mime(raw) or mime).split('/')[-1].lower()
    if fmt == 'jpg': fmt = 'jpeg'
    if fmt not in ('png', 'jpeg'): raise ValueError(f"Jev only supports PNG and JPEG images, got {fmt!r}")
    return fmt, b64

def _register_img(img:InputImage, assets:dict, max_sz:int=1568) -> str:
    fmt, b64 = _img_bytes_fmt(img, max_sz=max_sz)
    key = f'__img_{hashlib.sha256(b64.encode()).hexdigest()[:12]}__'
    assets.setdefault(key, dict(type='image', format=fmt, data_base64=b64))
    return key

def prep_jev_state(
    state, # String, JSON dict/list, `Msg`, `list[Msg]`, `InputImage`, or nested combination
    assets:dict=None, # Optional caller-supplied Jev `assets` dict to merge into
    max_sz:int=1568, # Maximum long-edge pixels for lifted `InputImage` assets
) -> tuple:
    "Normalize `state` for Jev using `lower_state`, returning `(state_json, assets_dict)`."
    out_assets = dict(assets) if assets else {}
    def _on_media(p:Media):
        if isinstance(p, InputImage): return _register_img(p, out_assets, max_sz=max_sz)
        raise ValueError(f"Jev does not support {type(p).__name__} inputs; only PNG/JPEG InputImage is supported")
    res = lower_state(state, on_media=_on_media)
    if res is UNSET or (isinstance(state, (list, tuple)) and state and not res):
        raise ValueError('`state` has no non-omitted content after lowering')
    return res, out_assets

def _jev_question(q:dict) -> dict:
    q = norm_question(q)
    if q['type'] == 'score': q['criteria'] = score_criteria_list(q['criteria'])
    return q

def _mk_payload(
    state, # String, JSON dict/list, `Msg`, `list[Msg]`, or `InputImage`
    questions:dict, # `{name: question_dict}` mapping
    model:str=jev, # Jev model name or alias
    assets:dict=None, # Optional pre-built Jev `assets` mapping
    max_img_sz:int=1568, # Maximum long-edge pixels for lifted `InputImage` assets
    **kwargs, # Ignored provider-specific options from other adapters
) -> dict:
    "Build a Jev `POST /v1/systemone` request payload from canonical inputs."
    if not questions: raise ValueError('`questions` must be a non-empty mapping')
    st, asts = prep_jev_state(state, assets=assets, max_sz=max_img_sz)
    qs = {k: _jev_question(v) for k, v in questions.items()}
    body = dict(model=model, state=st, questions=qs)
    if asts: body['assets'] = asts
    return body

def _req_hdrs(
    body:dict, # Request body returned by `_mk_payload`
    headers:dict=None, # Extra caller headers to preserve
    long_context:bool=False, # Set `TypeSafe-Danger-Zone-Long-Context: true` (raises 64k/32k cap to 262k)?
    **kwargs,
) -> dict:
    "Compute per-request TypeSafe opt-in headers from `body` and call flags."
    hdrs = dict(headers) if headers else {}
    has_box = any(q.get('type') == 'box' for q in body.get('questions', {}).values())
    if body.get('assets') or has_box: hdrs.setdefault('TypeSafe-Danger-Zone-Images', 'true')
    if long_context: hdrs.setdefault('TypeSafe-Danger-Zone-Long-Context', 'true')
    return hdrs

def _norm_usage(resp:dict) -> Usage:
    "Normalize Jev's `{input_tokens, output_tokens}` usage dict into `Usage`."
    u = obj2dict(resp.get('usage') or {})
    inp, out = int(u.get('input_tokens', 0) or 0), int(u.get('output_tokens', 0) or 0)
    return Usage(prompt_tokens=inp, completion_tokens=out, total_tokens=inp + out, raw=u)

def _norm_response(
    resp, # Raw response returned by `cli.systemone.evaluate`
    model:str=None, # Fallback model name if omitted from `resp`
    questions:dict=None, # Optional canonical questions dict for completeness check and ordering
) -> Decision:
    "Convert a raw TypeSafe System One response into a canonical `Decision`."
    d = obj2dict(resp)
    ans = check_answers({k: norm_answer(v) for k, v in (d.get('answers') or {}).items()}, questions)
    return Decision(model=d.get('model') or model, answers=ans, usage=_norm_usage(d), api_name='jev', raw=d)

jev_provider = register_provider(Provider('jev', jev_spec, 'TYPESAFE_API_KEY', 'bearer', 'systemone.evaluate',
    _mk_payload, req_hdrs=_req_hdrs, norm_response=_norm_response, default_model=jev,
    opt_keys=('assets', 'max_img_sz', 'long_context'), base_url='https://api.typesafe.ai'))
