import asyncio, pytest
from fastcore.utils import dumps, first, loads
from fasttransport.errors import APIError
from aidialog.msg_parts import InputAudio, InputFile, InputImage, InputVideo, Msg, Part, Text, Thinking, ToolResult, ToolUse
from fastdecisions.utils import Usage, mk_provider_client, providers
from fastdecisions.types import BoxAnswer, Decision, NoulAnswer, RefusalAnswer, box, choice, gem_dec, jev, luna, noul, score
from fastdecisions.typesafe import (_mk_payload as jev_payload, _norm_response as jev_norm,
    _req_hdrs, jev_provider, jev_spec, prep_jev_state)
from fastdecisions.gemini import _mk_payload as gem_payload, _norm_response as gem_norm, gemini_provider, prep_gemini_input
from fastdecisions.openai import (_mk_payload as oai_payload, _norm_response as oai_norm, _openai_question,
    openai_provider, prep_openai_input)
from conftest import TICKET, red_rect_img, solid_red_img


def test_jev_state_payload_and_headers():
    assert (jev_spec.base_url, [o.name for o in jev_spec.ops]) == ('https://api.typesafe.ai', ['list', 'evaluate'])
    assert (providers['jev'], jev_provider.default_model) == (jev_provider, jev)

    img = solid_red_img(320)
    conv = [Msg('user', [Text('My order arrived broken.')]),
        Msg('assistant', [Thinking('check policy'), Text('I can refund that.'), ToolUse(id='1', name='refund', arguments=dict(order=42))]),
        Msg('tool', [ToolResult(id='1', name='refund', text=[Thinking('internal'), Text('refunded'), dict(ok=True)])])]
    st, asts = prep_jev_state(conv)
    assert asts == {}
    assert st[1] == dict(role='assistant', content=['I can refund that.', dict(type='tool_use', id='1', name='refund', arguments=dict(order=42))])
    assert st[2] == dict(role='tool', content=[dict(type='tool_result', id='1', name='refund', content=['refunded', dict(ok=True)])])

    t1 = [Msg('assistant', [ToolUse(id='a', name='lookup', arguments=dict(ticket=1)), ToolUse(id='b', name='lookup', arguments=dict(ticket=2))]),
        Msg('tool', [ToolResult(id='a', name='lookup', text='paid'), ToolResult(id='b', name='lookup', text='open')])]
    t2 = [t1[0], Msg('tool', [ToolResult(id='b', name='lookup', text='paid'), ToolResult(id='a', name='lookup', text='open')])]
    assert prep_jev_state(t1)[0] != prep_jev_state(t2)[0]
    assert prep_jev_state(dict(a=None, b=[None, Msg('user', [Text('hi')])]))[0] == dict(a=None, b=[None, dict(role='user', content='hi')])
    with pytest.raises(ValueError, match='non-omitted'): prep_jev_state(Msg('assistant', [Thinking('only')]))
    with pytest.raises(ValueError, match='non-omitted'): prep_jev_state([Msg('assistant', [Thinking('only')])])

    st_img, asts_img = prep_jev_state(Msg('user', [Text('Look at this photo:'), img]))
    img_key = first(asts_img)
    assert (len(asts_img), st_img) == (1, dict(role='user', content=['Look at this photo:', img_key]))
    assert asts_img[img_key]['format'] == 'png'
    assert prep_jev_state(img)[0] == img_key
    with pytest.raises(ValueError, match='does not support InputAudio'): prep_jev_state(InputAudio('data:audio/wav;base64,AA=='))

    p_basic = jev_payload('Hello', dict(urg=score(dict(low='Can wait', high='Today'), 'Urgency?')))
    assert p_basic['questions']['urg']['criteria'] == ['low: Can wait', 'high: Today']
    assert _req_hdrs(p_basic) == {}
    assert _req_hdrs(p_basic, long_context=True) == {'TypeSafe-Danger-Zone-Long-Context': 'true'}
    assert _req_hdrs(jev_payload('photo', dict(rect=box('Find the red rectangle.')))) == {'TypeSafe-Danger-Zone-Images': 'true'}
    with pytest.raises(ValueError, match='missing answer'): jev_norm(dict(answers={}), model=jev, questions=dict(a=noul('A?')))


def test_jev_cached_live():
    async def _run():
        cli = mk_provider_client(jev_provider)
        models_resp = await cli.models.list()
        assert 'jev-latest' in [m.name for m in models_resp.models]

        q = dict(billing=dict(type='noul', instructions='Is this message about billing?'))
        raw_resp = await jev_provider.op_fn(cli)(model=jev,
            state='I was charged twice for my subscription this month. Please refund the extra charge.', questions=q)
        assert raw_resp.answers.billing.type == 'noul' and raw_resp.answers.billing.noul > 0.8
        dec = jev_norm(raw_resp, model=jev, questions=q)
        assert isinstance(dec['billing'], NoulAnswer) and dec.cost > 0
        assert dec['billing'].confidence == pytest.approx(max(dec['billing'].noul, 1 - dec['billing'].noul))

        body_img = jev_payload(red_rect_img(),
            dict(has_red=noul('Does this image contain a red rectangle?'), red_box=box('Locate the red rectangle.')), model=jev)
        hdrs_img = _req_hdrs(body_img)
        assert hdrs_img['TypeSafe-Danger-Zone-Images'] == 'true'
        img_dec = jev_norm(await jev_provider.op_fn(cli)(**body_img, headers_=hdrs_img), model=jev, questions=body_img['questions'])
        assert isinstance(img_dec['red_box'], BoxAnswer) and img_dec['has_red'].noul > 0.7
        b = img_dec['red_box'].box
        assert 0.0 <= b.top < b.bottom <= 1.0 and 0.0 <= b.left < b.right <= 1.0
    asyncio.run(_run())


def test_gemini_input_payload_and_safety():
    img = solid_red_img(64)
    video = InputVideo('https://example.com/clip.mp4', start=1.5, end=8, fps=2)
    img_blk, vid_blk, doc_blk = prep_gemini_input([img, video, InputFile('https://example.com/inv.pdf')], resolution='low')
    assert (img_blk['type'], img_blk['mime_type'], img_blk['resolution']) == ('image', 'image/png', 'low')
    assert (vid_blk['type'], vid_blk['processing']) == ('video', dict(type='static', start_offset='1.5s', end_offset='8s', fps=2))
    assert doc_blk['type'] == 'document'
    with pytest.raises(ValueError, match='Unsupported InputImage source'): prep_gemini_input(InputImage('gs://bucket/photo.png'))

    t1 = [Msg('assistant', [Thinking('plan'), ToolUse(id='a', name='get', arguments=dict(x=1)), ToolUse(id='b', name='get', arguments=dict(x=2))]),
        Msg('tool', [ToolResult(id='a', name='get', text='yes'), ToolResult(id='b', name='get', text='no')])]
    t2 = [t1[0], Msg('tool', [ToolResult(id='b', name='get', text='yes'), ToolResult(id='a', name='get', text='no')])]
    p1, p2 = loads(s1 := prep_gemini_input(t1)), loads(prep_gemini_input(t2))
    assert 'plan' not in s1 and p1 != p2
    assert [[x['id'] for x in m['content']] for m in p1] == [['a', 'b'], ['a', 'b']]
    assert prep_gemini_input([Msg('user', [Text('Hi')]), Msg('assistant', [Text('Ok')])]) != prep_gemini_input([Msg('user', [Text('Hi\nassistant: Ok')])])
    nested = loads(prep_gemini_input(dict(id=7, miss=None, hist=[None, Msg('user', [Text('Refund')]), None])))
    assert nested == dict(id=7, miss=None, hist=[None, dict(role='user', content='Refund'), None])

    blks = prep_gemini_input([Msg('user', [Text('Inspect this:'), img])], resolution='low')
    assert [(b['type'], b.get('resolution')) for b in blks] == [('text', None), ('image', 'low')]
    assert loads(blks[0]['text']) == [dict(role='user', content='Inspect this:')]
    nblks = prep_gemini_input(dict(caption='Receipt', note=Msg('user', [img])), resolution='low')
    assert ([b['type'] for b in nblks], loads(nblks[0]['text'])) == (['text', 'image'], dict(caption='Receipt'))
    assert [b['type'] for b in prep_gemini_input(dict(note=Msg('user', [img])), resolution='low')] == ['image']
    with pytest.raises(ValueError, match='empty'): prep_gemini_input([Msg('assistant', [Thinking('only')])])
    with pytest.raises(ValueError, match='empty'): prep_gemini_input([])
    with pytest.raises(ValueError, match='non-empty'): prep_gemini_input('')

    qs_check = dict(flag=noul('Prior contact?', true='Mentions earlier ticket', false='First message'),
        team=choice(['billing', 'shipping'], 'Which team?'), urg=score(dict(low='Can wait', high='Today'), 'Urgency?'))
    p_check = gem_payload('Hello', qs_check)
    assert p_check['questions']['flag']['criteria'] == dict(true_description='Mentions earlier ticket', false_description='First message')
    assert p_check['questions']['team']['criteria'] == dict(billing='', shipping='')
    assert p_check['questions']['urg']['criteria'] == ['low: Can wait', 'high: Today']
    with pytest.raises(NotImplementedError, match="does not support 'box'"): gem_payload('photo', dict(r=box('Find box')))

    blocked = dict(answers={}, prompt_feedback=dict(block_reason='safety', block_reason_message='Blocked by safety policy'))
    with pytest.raises(APIError, match='Blocked by safety policy'): gem_norm(blocked, model=gem_dec)
    partial = dict(answers=dict(a=dict(type='noul', noul=0.9)))
    with pytest.raises(ValueError, match='missing answer'): gem_norm(partial, model=gem_dec, questions=dict(a=noul('A?'), b=noul('B?')))
    cli_custom = mk_provider_client(gemini_provider, base_url='http://localhost:9')
    assert (cli_custom.transport.retries, cli_custom.transport.follow_redirects, cli_custom.transport.base_headers) == (0, False, {})
    assert gemini_provider.default_model == gem_dec


def test_gemini_cached_live():
    async def _run():
        cli = mk_provider_client(gemini_provider)
        qs = dict(billing=noul('Is this message about billing?'),
            prior_contact=noul('Has the customer contacted support about this before?',
                true='Mentions a prior attempt, ticket, or waiting for a reply', false='No sign of any previous contact'),
            tone=choice(dict(angry='Upset or hostile', calm='Neutral or polite', excited='Enthusiastic'), 'What is the tone of this message?'),
            urgency=score(['Can wait', 'Needs attention this week', 'Needs attention today'], 'How urgent is this message?'))
        raw_batch = await gemini_provider.op_fn(cli)(**gem_payload(TICKET, qs))
        batch_dec = gem_norm(raw_batch, model=gem_dec, questions=qs)
        assert list(batch_dec) == list(qs)
        assert (batch_dec.model, batch_dec.tone.choice) == (gem_dec, 'angry')
        assert batch_dec.billing.noul > 0.7 and batch_dec.prior_contact.noul > 0.5 and batch_dec.urgency.score > 1.0 and batch_dec.cost > 0

        body_img = gem_payload(red_rect_img(), dict(has_red=noul('Does this image contain a red rectangle?'),
            color=choice(['red', 'blue', 'green'], 'What color is the rectangle?')), resolution='low')
        img_dec = gem_norm(await gemini_provider.op_fn(cli)(**body_img), model=gem_dec)
        assert img_dec.has_red.noul > 0.7 and 'input_tokens_by_modality' in img_dec.usage.raw and img_dec.color.choice == 'red'
    asyncio.run(_run())


def test_openai_input():
    img = solid_red_img(32)
    assert prep_openai_input([Text('hello')])[0]['content'] == [dict(type='input_text', text='hello')]
    tr = ToolResult(id='c1', name='lookup', text=[Thinking('SECRET_T'), Text('ok')], raw=dict(secret='SECRET_R'))
    assert prep_openai_input(tr)[0]['content'] == [dict(type='input_json', data=dict(type='tool_result', name='lookup', content=['ok'], id='c1'))]
    with pytest.raises(ValueError, match='does not support InputAudio'): prep_openai_input(InputAudio('data:audio/wav;base64,AA=='))
    with pytest.raises(ValueError, match='does not support InputFile'): prep_openai_input(InputFile('https://example.com/doc.pdf'))
    class _UnknownPart(Part): pass
    with pytest.raises(ValueError, match='Unsupported Part type'): prep_openai_input(_UnknownPart())

    assert prep_openai_input('Hello') == 'Hello'
    nested_in = prep_openai_input(dict(ticket_id=7, history=[Msg('assistant', [Thinking('skip')]), Msg('user', [Text('Refund me')])], note=None))
    assert nested_in == [dict(type='message', role='user', content=[dict(type='input_json',
        data=dict(ticket_id=7, history=[dict(role='user', content='Refund me')], note=None))])]
    assert dumps(nested_in)
    nested_img = prep_openai_input(dict(ticket_id=7, photo=img), detail='low')
    assert ([p['type'] for p in nested_img[0]['content']], nested_img[0]['content'][1]['detail']) == (['input_json', 'input_image'], 'low')


def test_openai_tool_history():
    m_asst = Msg('assistant', [Thinking('check policy'), ToolUse(id='s1', name='web_search', arguments={}, server=True),
        ToolUse(id='c1', name='refund', arguments=dict(order=42)), Text('I issued a refund.')],
        raw=[dict(type='reasoning', summary=[])], raw_api='openai')
    conv = [Msg('developer', [Text('Support transcript')]), Msg('user', [Text('My order arrived broken.')]), m_asst,
        Msg('tool', [ToolResult(id='s1', name='web_search', text='ignored server result'), ToolResult(id='c1', name='refund', text='refunded')])]
    oai_conv = prep_openai_input(conv)
    assert [x['type'] for x in oai_conv] == ['message', 'message', 'function_call', 'message', 'function_call_output']
    assert oai_conv[2] == dict(type='function_call', call_id='c1', name='refund', arguments='{"order": 42}')
    assert oai_conv[4] == dict(type='function_call_output', call_id='c1', output='refunded')

    srv_only = [Msg('assistant', [ToolUse(id='s1', name='web_search', arguments={}, server=True)]),
        Msg('tool', [ToolResult(id='s1', name='web_search', text='res')])]
    with pytest.raises(ValueError, match='no OpenAI Decisions input items'): prep_openai_input(Msg('assistant', [Thinking('only')]))
    with pytest.raises(ValueError, match='no OpenAI Decisions input items'): prep_openai_input(srv_only)
    with pytest.raises(ValueError, match='no OpenAI Decisions input items'): prep_openai_input([m.content[0] for m in srv_only])
    with pytest.raises(ValueError, match='must not be empty'): prep_openai_input([])
    for invalid in [Text('oops'), srv_only[0].content[0]]:
        with pytest.raises(ValueError, match='only accept ToolResult'): prep_openai_input(Msg('tool', [invalid]))


def test_openai_payload():
    img = solid_red_img(32)
    q_prior = _openai_question('prior', noul('Prior contact?', true='Mentions previous ticket', false='First contact'))
    assert q_prior == dict(type='predicate', name='prior', instructions='Prior contact?\nTrue if: Mentions previous ticket\nFalse if: First contact')
    assert _openai_question('tone', choice(['angry', 'calm'], 'Tone?'))['choices'] == [dict(value='angry'), dict(value='calm')]
    assert _openai_question('sev', score(dict(low='Cosmetic', high='Blocked'), 'Severity?'))['levels'] == [
        dict(label='low', description='Cosmetic'), dict(label='high', description='Blocked')]
    with pytest.raises(NotImplementedError): _openai_question('rect', box('Locate red box'))

    p_oai = oai_payload('Fix this today!', dict(urgent='Urgent?'), prompt_cache_key='triage-v1',
        prompt_cache_options=dict(mode='implicit'), safety_identifier='user-1')
    assert (p_oai['model'], p_oai['prompt_cache_key'], p_oai['safety_identifier']) == (luna, 'triage-v1', 'user-1')
    assert oai_payload(img, dict(red='Red?'), detail='low')['input'][0]['content'][0]['detail'] == 'low'
    with pytest.raises(ValueError, match='non-empty'): oai_payload('hi', {})


def test_openai_normalization():
    mixed_raw = dict(model=luna, answers=[dict(type='predicate', name='ok', probability=0.9), dict(type='refusal', name='blocked')],
        usage=dict(input_tokens=1000, input_tokens_details=dict(cached_tokens=400, cache_write_tokens=100), output_tokens=0, total_tokens=1000))
    mixed_dec = oai_norm(mixed_raw, model=luna, questions=dict(ok='Ok?', blocked='Blocked?'))
    assert (isinstance(mixed_dec.ok, NoulAnswer), isinstance(mixed_dec.blocked, RefusalAnswer)) == (True, True)
    assert mixed_dec.cost == pytest.approx(500 * 1e-7 + 400 * 1e-8 + 100 * 1.25e-7)
    assert Decision(luna, {}, usage=Usage(prompt_tokens=300_000, cached_tokens=100_000), api_name='openai').cost == pytest.approx(
        200_000 * 2e-7 + 100_000 * 2e-8)
    dup_raw = dict(model=luna, answers=[dict(type='predicate', name='ok', probability=0.9), dict(type='predicate', name='ok', probability=0.1)])
    with pytest.raises(ValueError, match='Duplicate answer'): oai_norm(dup_raw, model=luna)
    with pytest.raises(ValueError, match='missing answer'): oai_norm(mixed_raw, model=luna, questions=dict(ok='Ok?', blocked='Blocked?', extra='Extra?'))
    assert (providers['openai'], openai_provider.default_model) == (openai_provider, luna)


def test_openai_cached_live():
    async def _run():
        cli = mk_provider_client(openai_provider)
        op = openai_provider.op_fn(cli)
        raw_resp = await op(model=luna, input='I was charged twice for my subscription this month. Please refund the extra charge.',
            questions=[dict(type='predicate', name='billing', instructions='Is this message about billing?')])
        dec = oai_norm(raw_resp, model=luna)
        assert (raw_resp.answers[0].type, raw_resp.answers[0].name) == ('predicate', 'billing')
        assert dec.billing.noul > 0.8 and dec.cost > 0

        order_state = dict(order_id=42, charges=[dict(amount=29.0, status='settled'), dict(amount=29.0, status='settled')],
            history=[Msg('user', [Text('I was charged twice and opened a ticket yesterday.')])])
        qs_json = dict(duplicate='Does this record show a duplicate charge?',
            prior=noul('Did the customer contact support before?', true='Mentions an earlier ticket or attempt', false='First contact'),
            severity=score(dict(low='Minor inconvenience', high='Billing error needing refund'), 'How severe is this issue?'))
        body_json = oai_payload(order_state, qs_json, model=luna, prompt_cache_key='oai-wire-v1')
        json_dec = oai_norm(await op(**body_json), model=luna, questions=qs_json)
        assert json_dec.duplicate.noul > 0.7 and json_dec.prior.noul > 0.7 and json_dec.severity.score > 0.5
        assert json_dec.severity.legend == {'0': 'low: Minor inconvenience', '1': 'high: Billing error needing refund'}

        m1 = Msg('assistant', [Thinking('Check order status first'), ToolUse(id='s1', name='web_search', arguments={}, server=True),
            ToolUse(id='call_1', name='refund_order', arguments=dict(order_id=42))])
        m2 = Msg('tool', [ToolResult(id='s1', name='web_search', text='ignored server result'),
            ToolResult(id='call_1', name='refund_order', text='Full refund issued')])
        history = [Msg('user', [Text('My parcel arrived smashed.')]), m1, m2,
            Msg('assistant', [Text('I have issued a full refund to your card.')]), Msg('user', [Text('Thanks, that solves it!')])]
        body_hist = oai_payload(history, dict(refunded='Did the assistant issue a refund via a tool call?',
            resolved='Did the customer confirm their issue is resolved?'), model=luna)
        hist_dec = oai_norm(await op(**body_hist), model=luna)
        assert hist_dec.refunded.noul > 0.7 and hist_dec.resolved.noul > 0.7

        body_img = oai_payload(solid_red_img(32), dict(is_red='Is this image mostly red?'), model=luna, detail='low')
        assert body_img['input'][0]['content'][0]['detail'] == 'low'
        img_dec = oai_norm(await op(**body_img), model=luna)
        assert img_dec.is_red.noul > 0.7
    asyncio.run(_run())
