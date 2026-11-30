import asyncio
from unittest.mock import patch
import pytest
from fastcore.utils import L
from aidialog.msg_parts import Msg, Text, Thinking
from fastdecisions.utils import Usage, providers
from fastdecisions.types import Decision, NoulAnswer, choice, gem_dec, jev, luna, noul, score
from fastdecisions.typesafe import jev_provider
from fastdecisions.gemini import gemini_provider
from fastdecisions.openai import openai_provider
from fastdecisions.core import Decider, _norm_questions, adecide, decide, mk_client, resolve_provider
from conftest import TICKET, red_rect_img


def test_provider_routing_questions_and_options():
    assert set(providers) == {'jev', 'gemini', 'openai'}
    c_jev, p_jev, m_jev = mk_client('typesafe/jev-1.14.0', api_key='test-k')
    c_gem, p_gem, m_gem = mk_client('gemini', api_key='test-k')
    c_oai, p_oai, m_oai = mk_client(api_name='openai', api_key='test-k')
    c_oai_url, p_oai_url, m_oai_url = mk_client(luna, base_url='http://localhost:9')
    c_oai_pfx, p_oai_pfx, m_oai_pfx = mk_client('openai/luna', api_key='test-k', base_url='http://localhost:9')
    c_cus, p_cus, m_cus = mk_client('my-local-clef', base_url='http://localhost:8000')

    assert (p_jev.name, m_jev, c_jev.transport.retries, c_jev.transport.follow_redirects) == ('jev', jev, 0, False)
    assert (p_gem.name, m_gem, c_gem.decisions.evaluate.base_url) == ('gemini', gem_dec, gemini_provider.base_url)
    assert (p_oai.name, m_oai, c_oai.decisions.evaluate.base_url) == ('openai', luna, openai_provider.base_url)
    assert resolve_provider(api_name='gemini') == (gemini_provider, gem_dec)
    assert resolve_provider(api_name='typesafe') == (jev_provider, jev)
    assert (p_oai_url.name, m_oai_url, c_oai_url.transport.base_headers) == ('openai', luna, {})
    assert (p_oai_pfx.name, m_oai_pfx, c_oai_pfx.transport.base_headers) == ('openai', luna, {'Authorization': 'Bearer test-k'})
    assert (p_cus.name, m_cus, c_cus.transport.base_headers) == ('jev', 'my-local-clef', {})
    with pytest.raises(ValueError, match='Unknown provider'): mk_client('m', api_name='bogus', api_key='k')
    with pytest.raises(ValueError, match='cannot be auto-resolved'): mk_client('unknown-model', api_key='k')

    assert _norm_questions('Is this urgent?') == dict(answer=noul('Is this urgent?'))
    assert _norm_questions(choice(['a', 'b'], 'Pick one')) == dict(answer=choice(['a', 'b'], 'Pick one'))
    assert _norm_questions(dict(urgent='Is this urgent?')) == dict(urgent=noul('Is this urgent?'))
    with pytest.raises(ValueError, match='non-empty'): _norm_questions({})

    async def _bad_calls():
        with pytest.raises(TypeError, match='saftey_identifier'): await adecide('hi', 'ok?', model=luna, saftey_identifier='x')
        with pytest.raises(ValueError, match='not both'): await adecide('hi', 'ok?', api_key='a', oauth_token='b')
    asyncio.run(_bad_calls())


def test_decider_repr_and_batch_control():
    secret_d = Decider('ok?', api_name='openai', api_key='sk-secret', oauth_token='tok-secret', xtra_hdrs={'X-Auth': 'hdr-secret'})
    r = repr(secret_d)
    assert luna in r and all(s not in r for s in ('sk-secret', 'tok-secret', 'hdr-secret'))

    async def _run():
        with pytest.raises(ValueError, match='n_workers'): await Decider('ok?').batch(['a'], max_concurrency=0)
        seen, got_kw = [], {}
        async def _stub(st, *a, **kw):
            seen.append(st)
            got_kw.update(kw)
            await asyncio.sleep(0.01)
            if st == 'bad': raise RuntimeError('boom')
            return Decision(model=jev, answers=dict(answer=NoulAnswer(0.9)), usage=Usage(prompt_tokens=10, total_tokens=10))
        d = Decider('ok?', model=jev)
        with patch('fastdecisions.core.adecide', side_effect=_stub):
            with pytest.raises(RuntimeError, match='boom'): await d.batch(['bad', 'b', 'c'], max_concurrency=1)
            await asyncio.sleep(0.05)
            assert (seen, d.usage.prompt_tokens) == (['bad'], 0)
            seen.clear()
            res_str = await d.batch('yes', timeout=30)
            assert (seen, len(res_str), isinstance(res_str, L), got_kw.get('timeout')) == (['yes'], 1, True, 30)
            res_exc = await d.batch(['bad', 'ok'], max_concurrency=1, return_exceptions=True)
            assert (isinstance(res_exc[0], RuntimeError), isinstance(res_exc[1], Decision)) == (True, True)
    asyncio.run(_run())


def test_cross_provider_cached_live():
    async def _run():
        r_quick = await adecide(TICKET, 'Is this message about billing?', model=jev)
        assert r_quick.answer.noul > 0.7
        assert decide(TICKET, 'Is this message about billing?', model=jev).answer.noul == pytest.approx(r_quick.answer.noul)

        qs = dict(billing='Is this message about billing?',
            prior_contact=noul('Has the customer contacted support about this before?',
                true='Mentions a prior attempt, ticket, or waiting for a reply', false='No sign of any previous contact'),
            tone=choice(['angry', 'calm', 'excited'], 'What is the tone of this message?'),
            urgency=score(['Can wait', 'Needs attention this week', 'Needs attention today'], 'How urgent is this message?'))
        for m in (jev, gem_dec, luna):
            r = await adecide(TICKET, qs, model=m)
            assert r.billing.noul > 0.7 and r.prior_contact.noul > 0.5 and r.urgency.score > 1.0
            assert r.tone.choice == 'angry' and r.cost > 0

        history = [Msg('user', [Text('My parcel arrived smashed.')]),
            Msg('assistant', [Thinking('Check order status first'), Text('I am sorry to hear that. I have issued a full refund to your card.')]),
            Msg('user', [Text('Thanks, that solves it!')])]
        for m in (jev, gem_dec, luna):
            assert (await adecide(history, dict(resolved='Did the customer confirm their issue is resolved?'), model=m)).resolved.noul > 0.7

        vis_qs = dict(has_red='Does this image contain a red rectangle?', color=choice(['red', 'blue', 'green'], 'Main shape color?'))
        red_img = red_rect_img()
        for m in (jev, gem_dec, luna):
            r = await adecide(red_img, vis_qs, model=m, resolution='low')
            assert r.has_red.noul > 0.7 and r.color.choice == 'red'

        triage = Decider(dict(billing='Is this about billing?', tone=choice(['angry', 'calm', 'excited'], 'Tone?')), model=jev)
        tickets = ['You double-charged my card and I want an immediate refund!',
            'Love the new dark mode, great work team!',
            'Could you explain how to export a CSV from my dashboard?']
        batch_res = await triage.batch(tickets)
        assert len(batch_res) == 3
        assert [r.tone.choice for r in batch_res] == ['angry', 'excited', 'calm']
        assert batch_res[0].billing.noul > 0.7 and batch_res[1].billing.noul < 0.3
        assert triage.usage.prompt_tokens > 0 and triage.cost > 0
    asyncio.run(_run())
