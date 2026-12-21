import os
from pathlib import Path
import pytest
from cachy.core import enable_cachy
from aidialog.msg_parts import InputImage, to_data_url
from fastdecisions.core import vendor_doms

ROOT = Path(__file__).resolve().parent.parent
TICKET = 'I was charged twice for my subscription this month and nobody has replied yet. Fix this today!'


@pytest.fixture(scope='session', autouse=True)
def _offline_cache():
    for k in ('TYPESAFE_API_KEY', 'GEMINI_API_KEY', 'OPENAI_API_KEY'): os.environ.setdefault(k, 'dummy')
    enable_cachy(cache_dir=ROOT, doms=vendor_doms, hdrs=('content-type',))


# Cachy keys include the PNG bytes, which can differ across Pillow builds.
def _png(name): return InputImage(to_data_url(Path(__file__).with_name(name)), mime='image/png')

RED_RECT = _png('red_rect.png')
SOLID_RED = _png('solid_red.png')
