import asyncio, base64, io
from collections.abc import Mapping
import pytest
from PIL import Image as PImg
from fastcore.utils import UNSET, dict2obj, img_bytes
from fastspec.spec import SpecParser
from fasttransport.errors import APIError
from aidialog.msg_parts import InputImage, Msg, Part, Text, Thinking, ToolResult, ToolUse
from fastdecisions.utils import (ContextWindowExceededError, Provider, Usage, _classify_error, _retry_call,
    _spec_from_openapi, calc_cost, get_api_key, get_model_info, infer_api_name, load_spec, mk_provider_client,
    price_tier, resize_b64, resolve_model, split_vendor, tier_rate)
from fastdecisions.types import (BoxCoordinates, Decision, RefusalAnswer, box, check_answers, choice, jev,
    lower_state, norm_answer, norm_question, noul, score, score_criteria_list)


def test_usage_and_pricing():
    u1 = Usage(prompt_tokens=120, completion_tokens=0, total_tokens=120)
    u2 = Usage(prompt_tokens=200, completion_tokens=0, total_tokens=200, cached_tokens=80)
    tot = u1 + u2
    assert (tot.prompt_tokens, tot.total_tokens, tot.cached_tokens) == (320, 320, 80)

    jev_meta, gem_meta, oai_meta = [get_model_info(m) for m in ('jev-1.14.0', 'gemini-decision-1', 'gpt-6-luna')]
    assert (jev_meta.input_cost_per_token, jev_meta.output_cost_per_token) == (4.2e-8, 0.0)
    assert (gem_meta.input_cost_per_token, gem_meta.output_cost_per_token, gem_meta.cache_read_input_token_cost) == (1e-7, 0.0, 1e-7)
    assert (oai_meta.input_cost_per_token, oai_meta.output_cost_per_token, oai_meta.cache_read_input_token_cost) == (1e-7, 0.0, 1e-8)
    assert get_model_info('models/gemini-decision-1').input_cost_per_token == 1e-7
    assert get_model_info('oai_dec') == oai_meta
    assert get_model_info('typesafe/jev-1.14.0').input_cost_per_token == 4.2e-8
    assert get_model_info('jev-1.14.0', 'typesafe').input_cost_per_token == 4.2e-8
    assert (infer_api_name('gpt-6-luna'), infer_api_name('o3-mini')) == ('openai', None)

    assert price_tier(oai_meta, 100_000) == ''
    assert price_tier(oai_meta, 300_000) == '_above_272k_tokens'
    assert tier_rate(oai_meta, 'input_cost_per_token', '_above_272k_tokens') == 2e-7
    assert calc_cost(Usage(prompt_tokens=1000), jev_meta) == pytest.approx(1000 * 4.2e-8)
    assert calc_cost(Usage(prompt_tokens=1000, cached_tokens=400), gem_meta) == pytest.approx(1000 * 1e-7)
    assert calc_cost(Usage(prompt_tokens=300_000, cached_tokens=100_000, cache_creation_tokens=50_000), oai_meta) == pytest.approx(
        150_000 * 2e-7 + 100_000 * 2e-8 + 50_000 * 2.5e-7)


def test_provider_client_keys_specs_and_resize():
    sp = SpecParser.from_openapi(dict2obj(dict(openapi='3.1.0', servers=[dict(url='https://api.example.com')],
        paths={'/v1/eval': dict(post=dict(operationId='eval_post', summary='Evaluate'))})))
    p = Provider('demo', sp, '_FD_DEMO_KEY_', 'bearer', 'eval.eval_post', lambda *a, **kw: {}, default_model='demo-1', opt_keys=('flag',))
    cli_def = mk_provider_client(p, api_key='secret')
    cli_custom = mk_provider_client(p, base_url='http://localhost:9')
    assert (cli_def.transport.retries, cli_def.transport.follow_redirects, cli_def.transport.base_headers) == (
        0, False, {'Authorization': 'Bearer secret'})
    assert (cli_custom.ops[0].base_url, cli_custom.transport.base_headers) == ('http://localhost:9', {})
    assert (p.default_model, p.op_fn(cli_def).__name__) == ('demo-1', 'eval_post')
    with pytest.raises(ValueError, match='not both'): mk_provider_client(p, api_key='a', oauth_token='b')

    assert split_vendor('jev/jev-latest') == ('jev', 'jev-latest')
    assert split_vendor('typesafe/jev-1.14.0') == ('jev', 'jev-1.14.0')
    assert split_vendor('gpt-6-luna') == (None, 'gpt-6-luna')
    assert resolve_model('jev/latest', {'latest': 'jev-1.14.0'}) == 'jev/jev-1.14.0'
    with pytest.raises(ValueError, match='Missing API key'): get_api_key(None, '_FASTDECISIONS_NONEXISTENT_KEY_')

    mini = dict(openapi='3.1.0', servers=[dict(url='https://example.com')],
        paths={'/v1/items': dict(get=dict(operationId='items_v1_get', summary='List items'))})
    rt = load_spec(_spec_from_openapi(mini, rename={'items_v1_get': 'list'}).to_dict())
    assert (rt.base_url, rt.ops[0].name, rt.ops[0].path) == ('https://example.com', 'list', '/v1/items')

    rect_b64 = base64.b64encode(img_bytes(PImg.new('RGB', (12, 4), 'red'))).decode()
    assert PImg.open(io.BytesIO(base64.b64decode(resize_b64(rect_b64, 6)))).size == (6, 2)
    assert PImg.open(io.BytesIO(base64.b64decode(resize_b64(rect_b64, 100)))).size == (12, 4)


def test_error_classification_and_retry():
    e_oai = APIError("This model's maximum context length is 4097 tokens", status_code=400, code='context_length_exceeded')
    e_gem = APIError("The input token count (300000) exceeds the maximum number of tokens allowed (262144).", status_code=400)
    e_jev = APIError("Request exceeded max_tokens_exceeded limit", status_code=400, code='max_tokens_exceeded', response='raw-resp')
    e_str = APIError("Invalid 'user': string_above_max_length", status_code=400)
    for e in (e_oai, e_gem, e_jev): assert isinstance(_classify_error(e), ContextWindowExceededError)
    assert (type(_classify_error(e_str)), _classify_error(e_jev).response) == (APIError, 'raw-resp')

    async def _run():
        attempts = 0
        async def flaky():
            nonlocal attempts
            attempts += 1
            if attempts < 2: raise APIError('rate limited', status_code=429, retryable=True)
            return 'ok'
        assert await _retry_call(flaky, retries=2, retry_delay=0) == 'ok'
        assert attempts == 2
        async def bad_req(): raise APIError('bad request', status_code=400, retryable=False)
        with pytest.raises(APIError, match='bad request'): await _retry_call(bad_req, retries=2, retry_delay=0)
        with pytest.raises(ValueError, match='retries'): await _retry_call(flaky, retries=-1)
    asyncio.run(_run())


def test_questions_and_validation():
    q_noul = noul('Is this about billing?', true='Mentions charges or refunds', false='General question')
    q_choice = choice(['billing', 'shipping', 'other'], 'Which team owns this ticket?')
    q_score = score(dict(low='Can wait', high='Today'), 'How urgent is this?')
    q_box = box('Locate the red rectangle.')
    assert q_noul == dict(type='noul', instructions='Is this about billing?',
        criteria={'true': 'Mentions charges or refunds', 'false': 'General question'})
    assert q_choice['criteria'] == dict(billing=None, shipping=None, other=None)
    assert score_criteria_list(q_score['criteria']) == ['low: Can wait', 'high: Today']
    assert q_box == dict(type='box', instructions='Locate the red rectangle.')
    assert norm_question('Urgent?') == noul('Urgent?')
    assert norm_question(dict(type='choice', criteria=['a', 'b']))['criteria'] == dict(a=None, b=None)

    with pytest.raises(ValueError, match='not both'): noul('x', true='a', criteria={'true': 'b'})
    with pytest.raises(ValueError, match='true_description'): noul('x', criteria={'true_description': 'a'})
    with pytest.raises(ValueError, match='at least 2'): choice('Color?', ['red', 'blue'])
    with pytest.raises(ValueError, match='at least 2'): score('low', 'Rate?')
    with pytest.raises(ValueError, match='at least 2'): norm_question(dict(type='choice', criteria='only_one'))
    with pytest.raises(ValueError, match='Unsupported question type'): norm_question(dict(type='bogus'))
    with pytest.raises(ValueError, match="requires non-empty 'criteria'"): norm_question(dict(type='score'))
    with pytest.raises(ValueError, match='Unsupported key'): norm_question(dict(type='noul', urgent='Urgent?'))
    with pytest.raises(ValueError, match='Unsupported key'): norm_question(dict(type='box', instructions='Find', criteria=[]))


def test_answers_check_answers_and_decision():
    a_noul = norm_answer(dict(type='noul', noul=0.12))
    a_choice = norm_answer(dict(type='choice', choice='angry', confidence=0.85, probabilities=dict(angry=0.85, calm=0.15)))
    a_score = norm_answer(dict(type='score', score=1.7, confidence=0.9, legend={'0': 'low', '1': 'med', '2': 'high'},
        probabilities={'0': 0.1, '1': 0.1, '2': 0.8}))
    a_box = norm_answer(dict(type='box', box=dict(top=0.2, bottom=0.6, left=0.1, right=0.7), confidence=0.9))
    a_refusal = norm_answer(dict(type='refusal', name='flagged'))

    assert a_noul.confidence == pytest.approx(0.88)
    assert a_choice.choice == 'angry'
    assert a_score.legend['2'] == 'high'
    assert a_box.box == BoxCoordinates(0.2, 0.6, 0.1, 0.7)
    assert isinstance(a_refusal, RefusalAnswer)
    with pytest.raises(ValueError, match='Unknown answer type'): norm_answer(dict(type='unknown'))

    checked = check_answers({'b': a_choice, 'a': a_noul}, {'a': noul('A?'), 'b': choice(['angry', 'calm'])})
    assert list(checked) == ['a', 'b']
    with pytest.raises(ValueError, match='missing answer'): check_answers({'a': a_noul}, {'a': noul('A?'), 'b': noul('B?')})

    dec = Decision(model=jev, answers=dict(billing=a_noul, tone=a_choice, urgency=a_score, rect=a_box, flagged=a_refusal),
        usage=Usage(prompt_tokens=150, completion_tokens=10, total_tokens=160))
    assert (len(dec), 'billing' in dec, dec['tone'].choice, dec.tone.choice, dec.answers.billing) == (5, True, 'angry', 'angry', a_noul)
    assert (list(dec), list(dec.keys()), dec.get('missing')) == (['billing', 'tone', 'urgency', 'rect', 'flagged'],
        ['billing', 'tone', 'urgency', 'rect', 'flagged'], None)
    assert dict(dec)['tone'] == a_choice
    assert isinstance(dec, Mapping)
    assert 'tone' in dir(dec) and 'pop' not in dir(dec)
    with pytest.raises(TypeError): dec['tone'] = a_noul
    with pytest.raises(AttributeError, match='no attribute'): _ = dec.missing
    assert dec.cost == pytest.approx(150 * 4.2e-8)
    md = dec._repr_markdown_()
    assert '::: details' in md and '<details>' not in md


def test_lower_state():
    state = dict(note=None, dropped=Thinking('hidden'),
        items=[None, Msg('assistant', [Thinking('only')]), Msg('user', [Text('hi'), InputImage('data:image/png;base64,AA==')])],
        tools=[Msg('assistant', [ToolUse(id='c1', name='lookup', arguments={'id': 7}), ToolUse(id='s1', name='web', arguments={}, server=True)]),
            Msg('tool', [ToolResult(id='c1', name='lookup', text=[Thinking('raw'), Text('ok'), None]), ToolResult(id='s1', name='web', text='srv')])])
    seen = []
    def _cap(p):
        seen.append(p)
        return f'[media:{len(seen)}]'
    lowered = lower_state(state, on_media=_cap)
    assert (lowered['note'], 'dropped' in lowered, len(seen)) == (None, False, 1)
    assert lowered['items'] == [None, dict(role='user', content=['hi', '[media:1]'])]
    assert lowered['tools'][0]['content'][0] == dict(type='tool_use', name='lookup', arguments={'id': 7}, id='c1')
    assert lowered['tools'][1]['content'][0] == dict(type='tool_result', name='lookup', content=['ok', None], id='c1')
    assert lower_state(Msg('assistant', [Thinking('only')])) is UNSET
    assert lower_state(dict(a=UNSET, b=None)) == dict(b=None)
    no_srv = lower_state(state['tools'], drop_server_tools=True)
    assert (len(no_srv[0]['content']), len(no_srv[1]['content'])) == (1, 1)

    class _CustomPart(Part): pass
    with pytest.raises(ValueError, match='Unsupported media part'): lower_state(InputImage('data:image/png;base64,AA=='))
    with pytest.raises(ValueError, match='Unsupported Part type'): lower_state(_CustomPart())
