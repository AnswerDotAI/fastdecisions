import os
from pathlib import Path
import pytest
from PIL import Image as PImg, ImageDraw
from cachy.core import enable_cachy
from fastcore.utils import img_bytes
from aidialog.msg_parts import InputImage, to_data_url
from fastdecisions.core import vendor_doms

ROOT = Path(__file__).resolve().parent.parent
TICKET = 'I was charged twice for my subscription this month and nobody has replied yet. Fix this today!'


@pytest.fixture(scope='session', autouse=True)
def _offline_cache():
    for k in ('TYPESAFE_API_KEY', 'GEMINI_API_KEY', 'OPENAI_API_KEY'): os.environ.setdefault(k, 'dummy')
    enable_cachy(cache_dir=ROOT, doms=vendor_doms, hdrs=('content-type',))


def red_rect_img() -> InputImage:
    canvas = PImg.new('RGB', (320, 320), 'white')
    ImageDraw.Draw(canvas).rectangle([80, 80, 240, 240], fill='red')
    return InputImage(to_data_url(img_bytes(canvas, fmt='PNG')), mime='image/png')


def solid_red_img(sz:int=32) -> InputImage: return InputImage(to_data_url(img_bytes(PImg.new('RGB', (sz, sz), 'red'))), mime='image/png')
