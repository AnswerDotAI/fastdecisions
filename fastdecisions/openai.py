"""OpenAI Decisions API adapter built on `fastspec.OpenAPIClient` for `gpt-6-luna`.

Loads the bundled offline spec (`fastdecisions/specs/openai.json`) for `POST /v1/decisions` and registers `openai_provider` (`OPENAI_API_KEY`, default model `gpt-6-luna`). `prep_openai_input` converts `Msg` histories into Decisions message and tool items, wraps structured dicts or lists in `input_json` parts, forwards `detail` on `input_image` parts, and strips `Thinking`, `Msg.raw`, and server-executed `ToolUse(server=True)` together with matching `ToolResult` items. Non-image media raise `ValueError`.

Translates `noul` questions to `predicate` (folding optional `true`/`false` criteria into `instructions`), raises `NotImplementedError` on `box` questions, rejects duplicate or missing answer names with `ValueError`, and maps per-question refusals to `RefusalAnswer`.
"""
# - order: 5
# - title: OpenAI Decisions

__all__ = ['openai_spec', 'openai_provider', 'prep_openai_input']

from fastcore.utils import *
from aidialog.msg_parts import Msg, Part, Text, Thinking, Refusal, Media, InputImage, ToolUse, ToolResult, tool_text
from .utils import Usage, Provider, register_provider, load_bundled_spec, model_aliases
from .types import (Decision, NoulAnswer, ChoiceAnswer, ScoreAnswer, RefusalAnswer, luna,
    norm_question, score_criteria_list, check_answers, lower_state)

openai_spec = load_bundled_spec('openai')
model_aliases.update(dict(luna=luna, oai_dec=luna))

def _sanid(id_str) -> str: return str(id_str or '')[:64]

def _img_part(p:Media, allow_img:bool=True, detail:str=None) -> dict:
    if not isinstance(p, InputImage):
        raise ValueError(f"OpenAI Decisions does not support {type(p).__name__} inputs; only InputImage is supported")
    if not allow_img: raise ValueError('OpenAI Decisions only supports InputImage in user messages and tool outputs')
    if not p.text: raise ValueError('InputImage has empty `text`')
    if not p.text.startswith(('data:', 'http://', 'https://')):
        raise ValueError(f"OpenAI Decisions requires a data URL or HTTP(S) URL for InputImage, got {p.text[:60]!r}")
    out = dict(type='input_image', image_url=p.text)
    if d := (detail or getattr(p, 'detail', None)): out['detail'] = d
    return out

def _lower_oai(obj, allow_img:bool=True, detail:str=None):
    imgs = []
    def _on_media(p):
        imgs.append(_img_part(p, allow_img=allow_img, detail=detail))
        return f'[image_{len(imgs)}]'
    return lower_state(obj, on_media=_on_media, drop_server_tools=True), imgs

def _json_parts(obj, allow_img:bool=True, detail:str=None) -> list[dict]:
    data, imgs = _lower_oai(obj, allow_img=allow_img, detail=detail)
    if data is UNSET: return imgs
    return [dict(type='input_json', data=data), *imgs]

def _user_parts(items, allow_img:bool=True, detail:str=None) -> list[dict]:
    parts = []
    for p in items:
        if isinstance(p, Thinking): continue
        if isinstance(p, (Text, Refusal)): parts.append(dict(type='input_text', text=p.text or ''))
        elif isinstance(p, Media): parts.append(_img_part(p, allow_img=allow_img, detail=detail))
        elif isinstance(p, (dict, list, tuple, Msg, Part)): parts.extend(_json_parts(p, allow_img=allow_img, detail=detail))
        elif isinstance(p, (str, int, float, bool)): parts.append(dict(type='input_text', text=str(p)))
        elif p is None: parts.append(dict(type='input_text', text='null'))
        else: raise ValueError(f"Unsupported OpenAI Decisions content item: {type(p).__name__}")
    return parts

def _tool_result_item(p:ToolResult, detail:str=None) -> dict:
    cid = _sanid(p.id or (p.raw or {}).get('call_id'))
    if isinstance(p.text, list): out = _user_parts(p.text, allow_img=True, detail=detail) or ''
    elif isinstance(p.text, Media): out = [_img_part(p.text, detail=detail)]
    else:
        data, imgs = _lower_oai(p.text, allow_img=True, detail=detail)
        if imgs: out = ([dict(type='input_json', data=data)] if data is not UNSET else []) + imgs
        else: out = '' if data is UNSET else tool_text(data)
    return dict(type='function_call_output', call_id=cid, output=out)

def _assistant_items(m:Msg, dropped_ids:set) -> list[dict]:
    items, buf = [], []
    def flush():
        if buf:
            items.append(dict(type='message', role='assistant', content=list(buf)))
            buf.clear()
    for p in m.content:
        if isinstance(p, Thinking): continue
        if isinstance(p, Text): buf.append(dict(type='output_text', text=p.text or ''))
        elif isinstance(p, Refusal): buf.append(dict(type='refusal', refusal=p.text or ''))
        elif isinstance(p, ToolUse):
            if getattr(p, 'server', False):
                if cid := _sanid(p.id): dropped_ids.add(cid)
                continue
            flush()
            args = p.arguments if isinstance(p.arguments, str) else dumps(p.arguments if p.arguments is not None else {})
            items.append(dict(type='function_call', call_id=_sanid(p.id), name=p.name, arguments=args))
        elif isinstance(p, Media): raise ValueError(f"OpenAI Decisions does not support {type(p).__name__} in assistant messages")
    flush()
    return items

def _msgs_to_openai(msgs:list[Msg], detail:str=None) -> list[dict]:
    items, dropped_ids = [], set()
    for m in msgs:
        if m.role in ('user', 'system', 'developer'):
            parts = _user_parts(m.content, allow_img=(m.role == 'user'), detail=detail)
            if parts: items.append(dict(type='message', role=m.role, content=parts))
        elif m.role == 'assistant': items.extend(_assistant_items(m, dropped_ids))
        elif m.role == 'tool':
            for p in m.content:
                if isinstance(p, ToolResult):
                    cid = _sanid(p.id or (p.raw or {}).get('call_id'))
                    if cid and cid in dropped_ids: continue
                    items.append(_tool_result_item(p, detail=detail))
                elif isinstance(p, Thinking): continue
                else: raise ValueError(f"OpenAI Decisions tool messages only accept ToolResult parts, got {type(p).__name__}")
        else: raise ValueError(f"Unsupported Msg role {m.role!r} for OpenAI Decisions")
    if not items: raise ValueError('`state` produced no OpenAI Decisions input items')
    return items

def prep_openai_input(
    state, # String, JSON dict/list, `Msg`, `list[Msg]`, `Part`, or `list[Part]`
    detail:str=None, # Optional OpenAI image detail level (e.g. `'low'`, `'high'`, `'auto'`)
):
    "Convert canonical `state` into an OpenAI Decisions `input` string or item list."
    if isinstance(state, str): return state
    if isinstance(state, Msg): return _msgs_to_openai([state], detail=detail)
    if isinstance(state, Part):
        parts = _user_parts([state], allow_img=True, detail=detail)
        if not parts: raise ValueError('`state` produced no OpenAI Decisions input items')
        return [dict(type='message', role='user', content=parts)]
    if isinstance(state, dict): return [dict(type='message', role='user', content=_json_parts(state, allow_img=True, detail=detail))]
    if isinstance(state, (list, tuple)):
        if not state: raise ValueError('`state` must not be empty')
        if all(isinstance(x, Msg) for x in state): return _msgs_to_openai(list(state), detail=detail)
        if all(isinstance(x, Part) for x in state):
            parts = _user_parts(state, allow_img=True, detail=detail)
            if not parts: raise ValueError('`state` produced no OpenAI Decisions input items')
            return [dict(type='message', role='user', content=parts)]
        return [dict(type='message', role='user', content=_json_parts(list(state), allow_img=True, detail=detail))]
    return str(state)

def _str_val(v) -> str: return v if isinstance(v, str) else dumps(v, ensure_ascii=False)

def _fold_noul_criteria(instructions, criteria:dict) -> str:
    lines = [_str_val(instructions)] if instructions not in (None, '') else []
    if (t := criteria.get('true')) not in (None, ''): lines.append(f'True if: {_str_val(t)}')
    if (f := criteria.get('false')) not in (None, ''): lines.append(f'False if: {_str_val(f)}')
    return '\n'.join(lines)

def _openai_question(name:str, q:dict) -> dict:
    q = norm_question(q)
    t = q['type']
    if t == 'box': raise NotImplementedError("OpenAI Decisions does not support 'box' questions")
    if t == 'noul':
        instr = _fold_noul_criteria(q.get('instructions'), q['criteria']) if q.get('criteria') else ('' if q.get('instructions') is None else _str_val(q['instructions']))
        return dict(type='predicate', name=name, instructions=instr)
    if t == 'choice':
        choices = [dict(value=k, **({'description': _str_val(v)} if v not in (None, '') else {})) for k, v in q['criteria'].items()]
        out = dict(type='choice', name=name, choices=choices)
    else:
        crit = q['criteria']
        if isinstance(crit, dict):
            levels = [dict(label=str(k), **({'description': _str_val(v)} if v not in (None, '') else {})) for k, v in crit.items()]
        else: levels = [dict(label=_str_val(c)) for c in crit]
        out = dict(type='score', name=name, levels=levels)
    if q.get('instructions') is not None: out['instructions'] = _str_val(q['instructions'])
    return out

def _mk_payload(
    state, # String, JSON dict/list, `Msg`, `list[Msg]`, or `InputImage`
    questions:dict, # `{name: question_dict}` mapping (1 to 400 questions)
    model:str=luna, # OpenAI decision model name
    detail:str=None, # Optional OpenAI image detail level (e.g. `'low'`, `'high'`, `'auto'`)
    prompt_cache_key:str=None, # Optional prompt cache routing key
    prompt_cache_options:dict=None, # Optional cache config, e.g. `{'mode': 'implicit'}` or `{'mode': 'explicit', 'ttl': '30m'}`
    safety_identifier:str=None, # Optional end-user safety identifier
    **kwargs, # Ignored provider-specific options from other adapters
) -> dict:
    "Build an OpenAI `POST /v1/decisions` request payload from Jev-canonical inputs."
    if not questions: raise ValueError('`questions` must be a non-empty mapping')
    body = dict(model=model, input=prep_openai_input(state, detail=detail),
        questions=[_openai_question(k, v) for k, v in questions.items()])
    if prompt_cache_key is not None: body['prompt_cache_key'] = prompt_cache_key
    if prompt_cache_options is not None: body['prompt_cache_options'] = prompt_cache_options
    if safety_identifier is not None: body['safety_identifier'] = safety_identifier
    return body

def _norm_usage(resp:dict) -> Usage:
    "Normalize OpenAI Decisions `usage` into `Usage`."
    u = obj2dict(resp.get('usage') or {})
    pt = int(u.get('input_tokens', 0) or 0)
    ct = int(u.get('output_tokens', 0) or 0)
    tt = int(u.get('total_tokens', pt + ct) or (pt + ct))
    pd = u.get('input_tokens_details') or {}
    cd = u.get('output_tokens_details') or {}
    cached = int(pd.get('cached_tokens', 0) or 0)
    cwrite = int(pd.get('cache_write_tokens', pd.get('cache_creation_tokens', 0)) or 0)
    reas = int(cd.get('reasoning_tokens', 0) or 0)
    return Usage(prompt_tokens=pt, completion_tokens=ct, total_tokens=tt,
        cached_tokens=cached, cache_creation_tokens=cwrite, reasoning_tokens=reas, raw=u)

def _norm_openai_answer(a:dict, q:dict=None):
    a = obj2dict(a)
    t = a.get('type')
    if t == 'predicate': return NoulAnswer(noul=a['probability'], confidence=a.get('confidence'), raw=a)
    if t == 'choice':
        probs = {p['value']: p['probability'] for p in a.get('probabilities', [])}
        return ChoiceAnswer(choice=a['choice'], confidence=a['confidence'], probabilities=probs, raw=a)
    if t == 'score':
        plist = a.get('probabilities', [])
        probs = {str(p['value']): p['probability'] for p in plist}
        if q and q.get('type') == 'score' and q.get('criteria'):
            legend = {str(i): c for i, c in enumerate(score_criteria_list(q['criteria']))}
        else: legend = {str(p['value']): p.get('label', str(p['value'])) for p in plist}
        return ScoreAnswer(score=a['score'], confidence=a['confidence'], probabilities=probs, legend=legend, raw=a)
    if t == 'refusal': return RefusalAnswer(raw=a)
    raise ValueError(f"Unknown OpenAI decision answer type {t!r}")

def _norm_response(
    resp, # Raw response returned by `cli.decisions.evaluate`
    model:str=None, # Fallback model name if omitted from `resp`
    questions:dict=None, # Optional canonical `{name: question_dict}` map to verify completeness and reconstruct `score` legends
) -> Decision:
    "Convert a raw OpenAI Decisions response into a canonical `Decision`."
    d = obj2dict(resp)
    raw_ans = d.get('answers') or []
    names = [a.get('name') or str(i) for i, a in enumerate(raw_ans)]
    if len(names) != len(set(names)):
        dups = [k for k in dict.fromkeys(names) if names.count(k) > 1]
        raise ValueError(f"Duplicate answer name(s) in OpenAI response: {dups}")
    ans = {name: _norm_openai_answer(a, q=questions.get(name) if questions else None) for name, a in zip(names, raw_ans)}
    return Decision(model=d.get('model') or model, answers=check_answers(ans, questions),
        usage=_norm_usage(d), api_name='openai', raw=d)

openai_provider = register_provider(Provider('openai', openai_spec, 'OPENAI_API_KEY', 'bearer', 'decisions.evaluate', _mk_payload,
    norm_response=_norm_response, default_model=luna, opt_keys=('detail', 'prompt_cache_key', 'prompt_cache_options', 'safety_identifier'),
    base_url='https://api.openai.com'))
