"""Canonical Jev-style question constructors, typed answer models, `Decision` results, and shared state lowering.

Build question dictionaries with `noul`, `choice`, `score`, and `box` (or pass raw Jev-compatible dicts validated by `norm_question`). `choice` and `score` normalize inputs with `listify` and require at least two options or levels; `noul` accepts only `'true'` and `'false'` criteria keys.

`Decision` is a read-only `Mapping` over an `AttrDict` of typed answers (`NoulAnswer`, `ChoiceAnswer`, `ScoreAnswer`, `BoxAnswer`, `RefusalAnswer`) with attribute access (`dec.q`), bracket access (`dec['q']`, required when a question name collides with `Decision` or `Mapping` attributes), `custom_dir` tab-completion, and estimated USD `cost`. `lower_state` recursively converts `aidialog.msg_parts` `Msg` and `Part` objects plus nested JSON, omitting `Thinking`, `Msg.raw`, and `UNSET` while preserving JSON `None` and tool call IDs.
"""
# - order: 2
# - title: Decision Types

__all__ = ['jev', 'gem_dec', 'luna', 'noul', 'choice', 'score', 'box', 'score_criteria_list', 'norm_question', 'NoulAnswer',
           'ChoiceAnswer', 'ScoreAnswer', 'BoxCoordinates', 'BoxAnswer', 'RefusalAnswer', 'norm_answer',
           'check_answers', 'Decision', 'lower_state']

from collections.abc import Mapping
from aidialog.msg_parts import Msg, Part, Text, Thinking, Refusal, Media, ToolUse, ToolResult
from fastcore.utils import *
from .utils import Usage, get_model_info, calc_cost

jev,gem_dec,luna = ('jev-1.14.0', 'gemini-decision-1', 'gpt-6-luna')

_Q_COMMON = frozenset(('type', 'instructions', 'criteria'))
_QUESTION_KEYS = dict(noul=_Q_COMMON, choice=_Q_COMMON, score=_Q_COMMON, box=frozenset(('type', 'instructions')))
_QUESTION_TYPES = frozenset(_QUESTION_KEYS)
_NOUL_CRITERIA_KEYS = frozenset(('true', 'false'))

def _check_noul_criteria(criteria) -> dict:
    if not isinstance(criteria, dict): raise TypeError(f"`noul` `criteria` must be a dict, got {type(criteria).__name__}")
    bad = set(criteria) - _NOUL_CRITERIA_KEYS
    if bad: raise ValueError(f"Unsupported `noul` criteria key(s): {sorted(bad)}; expected only 'true' and/or 'false'")
    return dict(criteria)

def noul(
    instructions=None, # Yes/no question or statement to evaluate
    *,
    true=None, # Optional description of what counts as yes/true
    false=None, # Optional description of what counts as no/false
    criteria:dict=None, # Optional explicit `{'true': ..., 'false': ...}` mapping
) -> dict:
    "Build a Jev `noul` (yes/no probability) question dictionary."
    q = dict(type='noul')
    if instructions is not None: q['instructions'] = instructions
    if criteria is not None and (true is not None or false is not None):
        raise ValueError('Pass either `criteria` or `true`/`false`, not both')
    if criteria is None and (true is not None or false is not None):
        criteria = {k: v for k, v in (('true', true), ('false', false)) if v is not None}
    if criteria is not None: q['criteria'] = _check_noul_criteria(criteria)
    return q

def choice(
    criteria, # Mapping `{option: description_or_None}` or sequence of at least 2 option names
    instructions=None, # Question guiding the selection
) -> dict:
    "Build a Jev `choice` (single-select classification) question dictionary."
    crit = dict(criteria) if isinstance(criteria, dict) else {str(k): None for k in listify(criteria)}
    if len(crit) < 2: raise ValueError('`choice` requires at least 2 options')
    q = dict(type='choice', criteria=crit)
    if instructions is not None: q['instructions'] = instructions
    return q

def score(
    criteria, # Ordered rubric list of level descriptions, or `{label: description}` mapping
    instructions=None, # Question describing what to rate
) -> dict:
    "Build a Jev `score` (ordered rubric rating) question dictionary."
    crit = dict(criteria) if isinstance(criteria, dict) else listify(criteria)
    if len(crit) < 2: raise ValueError('`score` requires at least 2 levels')
    q = dict(type='score', criteria=crit)
    if instructions is not None: q['instructions'] = instructions
    return q

def box(
    instructions=None, # Description of what to locate in the image (Jev 1.14+ only)
) -> dict:
    "Build a Jev `box` (spatial bounding box) question dictionary."
    q = dict(type='box')
    if instructions is not None: q['instructions'] = instructions
    return q

def score_criteria_list(criteria) -> list:
    "Convert a `score` rubric (list or `{label: description}` dict) into an ordered list."
    res = [f'{k}: {v}' if v not in (None, '') else str(k) for k, v in criteria.items()] if isinstance(criteria, dict) else listify(criteria)
    if len(res) < 2: raise ValueError('`score` requires at least 2 levels')
    return res

def norm_question(q) -> dict:
    "Validate a question dict (or bare string shorthand for `noul`) and return a shallow copy."
    if isinstance(q, str): return noul(q)
    if not isinstance(q, dict): raise TypeError(f'Question must be a dict or str, got {type(q).__name__}')
    t = q.get('type')
    if t not in _QUESTION_KEYS: raise ValueError(f"Unsupported question type {t!r}; expected one of {sorted(_QUESTION_KEYS)}")
    bad = set(q) - _QUESTION_KEYS[t]
    if bad: raise ValueError(f"Unsupported key(s) for {t!r} question: {sorted(bad)}; expected only {sorted(_QUESTION_KEYS[t])}")
    out = dict(q)
    if t == 'noul' and out.get('criteria') is not None: out['criteria'] = _check_noul_criteria(out['criteria'])
    if t in ('choice', 'score'):
        crit = out.get('criteria')
        if not crit: raise ValueError(f"Question of type {t!r} requires non-empty 'criteria'")
        if t == 'choice':
            out['criteria'] = dict(crit) if isinstance(crit, dict) else {str(k): None for k in listify(crit)}
            if len(out['criteria']) < 2: raise ValueError("Question of type 'choice' requires at least 2 options")
        else:
            out['criteria'] = dict(crit) if isinstance(crit, dict) else listify(crit)
            if len(out['criteria']) < 2: raise ValueError("Question of type 'score' requires at least 2 levels")
    return out

class _Answer(BasicRepr):
    def __init__(
        self,
        raw:dict=None, # Original provider answer dict
    ): self.raw = {} if raw is None else raw
    def __eq__(self, o): return type(o) is type(self) and self.__dict__ == o.__dict__

class NoulAnswer(_Answer):
    "Calibrated yes/no probability answer (`type='noul'`)."
    type = 'noul'
    def __init__(
        self,
        noul:float, # Probability of yes/true, in [0, 1]
        confidence:float=None, # Confidence in [0.5, 1]; defaults to `max(noul, 1 - noul)`
        raw:dict=None, # Original provider answer dict
    ):
        noul = float(noul)
        confidence = max(noul, 1.0 - noul) if confidence is None else float(confidence)
        store_attr(but='raw')
        super().__init__(raw)
    def _repr_markdown_(self): return f"`NoulAnswer(noul={self.noul:.3f}, confidence={self.confidence:.3f})`"

class ChoiceAnswer(_Answer):
    "Single-select classification answer (`type='choice'`)."
    type = 'choice'
    def __init__(
        self,
        choice:str, # Selected option name
        confidence:float, # Confidence in [0, 1]
        probabilities:dict, # `{option: probability}` mapping
        raw:dict=None, # Original provider answer dict
    ):
        confidence = float(confidence)
        probabilities = {k: float(v) for k, v in probabilities.items()}
        store_attr(but='raw')
        super().__init__(raw)
    def _repr_markdown_(self): return f"`ChoiceAnswer(choice={self.choice!r}, confidence={self.confidence:.3f})`"

class ScoreAnswer(_Answer):
    "Ordered rubric rating answer (`type='score'`)."
    type = 'score'
    def __init__(
        self,
        score:float, # Expected score (probability-weighted average of zero-based rubric indices)
        confidence:float, # Confidence in [0, 1]
        probabilities:dict, # `{level_index_str: probability}` mapping
        legend:dict, # `{level_index_str: criterion}` rubric mapping
        raw:dict=None, # Original provider answer dict
    ):
        score,confidence = float(score),float(confidence)
        probabilities = {str(k): float(v) for k, v in probabilities.items()}
        legend = {str(k): v for k, v in legend.items()}
        store_attr(but='raw')
        super().__init__(raw)
    def _repr_markdown_(self): return f"`ScoreAnswer(score={self.score:.3f}, confidence={self.confidence:.3f})`"

class BoxCoordinates(_Answer):
    "Normalized bounding-box edges as fractions of image height/width in [0, 1]."
    def __init__(self, top:float, bottom:float, left:float, right:float):
        top,bottom,left,right = float(top),float(bottom),float(left),float(right)
        store_attr()

class BoxAnswer(_Answer):
    "Spatial bounding-box answer (`type='box'`)."
    type = 'box'
    def __init__(
        self,
        box, # `BoxCoordinates` or dict with `top`, `bottom`, `left`, `right`
        confidence:float=None, # Confidence in [0, 1], or None when omitted
        raw:dict=None, # Original provider answer dict
    ):
        if isinstance(box, dict): box = BoxCoordinates(**{k: box[k] for k in ('top', 'bottom', 'left', 'right')})
        if confidence is not None: confidence = float(confidence)
        store_attr(but='raw')
        super().__init__(raw)
    def _repr_markdown_(self):
        b = self.box
        c = f", confidence={self.confidence:.3f}" if self.confidence is not None else ''
        return f"`BoxAnswer(top={b.top:.2f}, left={b.left:.2f}, bottom={b.bottom:.2f}, right={b.right:.2f}{c})`"

class RefusalAnswer(_Answer):
    "Per-question refusal answer (`type='refusal'`), returned by OpenAI when an individual question is refused."
    type = 'refusal'
    def _repr_markdown_(self): return "`RefusalAnswer()`"

_answer_types = dict(noul=lambda d: NoulAnswer(noul=d['noul'], confidence=d.get('confidence'), raw=d),
    choice=lambda d: ChoiceAnswer(choice=d['choice'], confidence=d['confidence'], probabilities=d['probabilities'], raw=d),
    score=lambda d: ScoreAnswer(score=d['score'], confidence=d['confidence'], probabilities=d['probabilities'], legend=d['legend'], raw=d),
    box=lambda d: BoxAnswer(box=d['box'], confidence=d.get('confidence'), raw=d),
    refusal=lambda d: RefusalAnswer(raw=d))

def norm_answer(d:dict):
    "Parse a canonical Jev-shaped answer dictionary into its typed answer object."
    d = obj2dict(d)
    t = d.get('type')
    if t not in _answer_types: raise ValueError(f"Unknown answer type {t!r}")
    return _answer_types[t](d)

def check_answers(
    answers:dict, # Normalized `{question_name: Answer}` mapping
    questions:dict=None, # Optional requested `{question_name: question}` mapping to verify completeness
) -> dict:
    "Verify every requested question in `questions` has an answer, ordering by `questions` when given."
    if not questions: return answers
    missing = [k for k in questions if k not in answers]
    if missing: raise ValueError(f"Provider response missing answer(s) for question(s): {missing}")
    return {**{k: answers[k] for k in questions}, **{k: v for k, v in answers.items() if k not in questions}}

def _ans_summary(a):
    if isinstance(a, NoulAnswer): return f'{a.noul:.3f}', f'{a.confidence:.3f}'
    if isinstance(a, ChoiceAnswer): return f'`{a.choice}`', f'{a.confidence:.3f}'
    if isinstance(a, ScoreAnswer): return f'{a.score:.3f}', f'{a.confidence:.3f}'
    if isinstance(a, BoxAnswer):
        b = a.box
        return f'({b.top:.2f}, {b.left:.2f}, {b.bottom:.2f}, {b.right:.2f})', (f'{a.confidence:.3f}' if a.confidence is not None else '-')
    if isinstance(a, RefusalAnswer): return 'refused', '-'
    return str(a), '-'

class Decision(Mapping, BasicRepr):
    "Read-only mapping of normalized decision answers alongside model, usage, and raw metadata."
    def __init__(
        self,
        model:str, # Model name returned by the provider (or requested when omitted)
        answers:dict, # `{question_name: Answer}` mapping
        usage:Usage=None, # Normalized token usage
        api_name:str=None, # Registered provider name, e.g. 'jev', 'gemini', 'openai'
        raw:dict=None, # Full provider response dict
    ):
        answers = AttrDict(answers)
        if usage is None: usage = Usage()
        if raw is None: raw = {}
        store_attr('model,answers,usage,api_name,raw')

    def __getitem__(self, k): return self.answers[k]
    def __iter__(self): return iter(self.answers)
    def __len__(self): return len(self.answers)
    def __eq__(self, o): return type(o) is type(self) and self.__dict__ == o.__dict__
    def __getattr__(self, k):
        if k.startswith('_'): raise AttributeError(k)
        if 'answers' in self.__dict__ and k in self.answers: return self.answers[k]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {k!r}")
    def __dir__(self): return custom_dir(self, list(self.answers))

    @property
    def cost(self) -> float:
        "Estimated USD cost using `usage`, `get_model_info`, and `calc_cost`."
        if self.usage and 'cost' in self.usage.raw: return self.usage.raw['cost']
        return calc_cost(self.usage, get_model_info(self.model, self.api_name))

    def _repr_markdown_(self):
        rows = ['| Question | Type | Value | Confidence |', '|---|---|---|---|']
        for k, a in self.answers.items():
            val, conf = _ans_summary(a)
            rows.append(f'| `{k}` | `{getattr(a, "type", type(a).__name__)}` | {val} | {conf} |')
        meta_bits = [f'model: `{self.model}`', f'tokens: {self.usage.prompt_tokens} in / {self.usage.completion_tokens} out']
        if self.cost: meta_bits.append(f'cost: &#36;{self.cost:.6f}')
        det = '\n'.join(f'- `{k}`: `{v}`' for k, v in self.answers.items())
        return '\n'.join(rows) + '\n\n::: details\n\n- ' + '\n- '.join(meta_bits) + f'\n{det}\n\n:::'

class _Lower:
    def __init__(self, drop_server_tools): self.dropped = set() if drop_server_tools else None

    def call_id(self, p): return p.id or (p.raw or {}).get('call_id')

    def omit(self, p):
        if isinstance(p, Thinking): return True
        if self.dropped is None: return False
        if isinstance(p, ToolUse) and p.server:
            if p.id: self.dropped.add(p.id)
            return True
        return isinstance(p, ToolResult) and self.call_id(p) in self.dropped

    def tool(self, p, on_media):
        if isinstance(p, ToolUse):
            args = self.lower(p.arguments, on_media)
            d = dict(type='tool_use', name=p.name, arguments=None if args is UNSET else args)
            cid = p.id
        else:
            content = self.lower(p.text, on_media)
            d = dict(type='tool_result', name=p.name, content='' if content is UNSET else content)
            cid = self.call_id(p)
        if cid is not None: d['id'] = cid
        return d

    def lower(self, x, on_media):
        if self.omit(x): return UNSET
        if isinstance(x, (Text, Refusal)): return x.text or ''
        if isinstance(x, Media):
            if on_media is None: raise ValueError(f"Unsupported media part: {type(x).__name__}")
            return on_media(x)
        if isinstance(x, (ToolUse, ToolResult)): return self.tool(x, on_media)
        if isinstance(x, Part): raise ValueError(f"Unsupported Part type: {type(x).__name__}")
        if isinstance(x, Msg):
            parts = self.lower(x.content, on_media)
            if not parts: return UNSET
            return dict(role=x.role, content=parts[0] if len(parts)==1 and isinstance(parts[0], str) else parts)
        if isinstance(x, dict): return {k: v for k, p in x.items() if (v := self.lower(p, on_media)) is not UNSET}
        if isinstance(x, (list, tuple)): return [v for p in x if (v := self.lower(p, on_media)) is not UNSET]
        return x

def lower_state(
    o, # Value, `Msg`, `Part`, or nested dict/list/tuple structure to lower to JSON-ready data
    on_media=None, # Optional callable `(p:Media) -> Any` returning a placeholder or `UNSET`; raises `ValueError` on `Media` when `None`
    *,
    drop_server_tools:bool=False, # Drop provider-executed `ToolUse(server=True)` parts and their matching `ToolResult`s?
):
    "Recursively lower `aidialog` `Msg`/`Part` objects into JSON-ready structures, returning `UNSET` for dropped items."
    return _Lower(drop_server_tools).lower(o, on_media)
