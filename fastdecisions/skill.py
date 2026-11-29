r"""Offload bulk filtering, triage, classification, rubric scoring, yes/no checks, and image bounding-box localization over text, JSON, conversations, or media to fast zero-output-token decision models (Jev, Gemini, OpenAI) instead of reading large inputs into your own context.

### Offloading decisions

- bulk triage: `await Decider(questions, model=...).batch(items)` scans documents, tickets, transcripts, or media so only threshold-crossing items enter context
- shared context: ask multiple questions over one `state` in a single call, paying input tokens once (zero output tokens billed)
- prefer over generative LLMs when probabilities, choices, rubric scores, or bounding boxes suffice
- `questions`: `{name: q}` (bare `str` = `noul(text)`), single question dict, or bare `str` (keyed as `'answer'`)

### Choosing a model

Model|Env|Media|Best for|Kwargs
-|-|-|-|-
`jev` (`jev-1.14.0`)|`TYPESAFE_API_KEY`|`InputImage` (PNG/JPEG, 280–1568 px)|cheapest (`$0.042/1M` in), only `box`|`assets`, `max_img_sz`, `long_context`
`gem_dec` (`gemini-decision-1`)|`GEMINI_API_KEY`|`InputImage`, `InputAudio`, `InputVideo`, `InputFile` (data URL or HTTP/HTTPS)|only audio, video, and PDFs|`resolution`
`luna` (`gpt-6-luna`)|`OPENAI_API_KEY`|`InputImage` (data URL or HTTP/HTTPS)|cached prefixes (`$0.01/1M` reads), native tool-call `Msg`, per-question `RefusalAnswer`|`detail`, `prompt_cache_key`, `prompt_cache_options`, `safety_identifier`

- routing: `model=None` with `api_name` uses that provider's default model (both omitted → `jev`); `'provider/model'` prefixes work too; unknown kwargs raise `TypeError`, while other providers' recognized options are ignored for portability

### Gotchas

- `.batch()` is separate because `list` is a valid single `state` (`list[Msg]`, `list[Part]`, JSON array)
- `Decision` is a read-only `Mapping` (`dec.q` or `dec['q']`); use brackets (`dec['cost']`, `dec['items']`) when a question name collides with `Decision` or `Mapping` attributes
- `box` raises `NotImplementedError` on Gemini and OpenAI; `noul` `true`/`false` criteria map natively on Jev/Gemini and fold into `instructions` on OpenAI
- confidence calibration differs per provider; tune thresholds per model (`NoulAnswer.confidence` defaults to `max(noul, 1 - noul)`)
- `Thinking` and `Msg.raw` are stripped automatically (plus `ToolUse(server=True)` and matching `ToolResult` on OpenAI); JSON `None` survives
- custom `base_url` without explicit credentials sends no env keys; `Decider.__repr__` hides credentials
"""

from . import (adecide, decide, Decider, noul, choice, score, box, jev, gem_dec, luna, Decision,
    NoulAnswer, ChoiceAnswer, ScoreAnswer, BoxAnswer, RefusalAnswer, Usage, APIError, ContextWindowExceededError)

__all__ = ['adecide', 'decide', 'Decider', 'noul', 'choice', 'score', 'box', 'jev', 'gem_dec', 'luna', 'Decision',
    'NoulAnswer', 'ChoiceAnswer', 'ScoreAnswer', 'BoxAnswer', 'RefusalAnswer', 'Usage', 'APIError', 'ContextWindowExceededError']
