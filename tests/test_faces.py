"""Face encoding fallbacks should work without dlib."""

from io import BytesIO
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from constants import FALLBACK_FACE_EDGE, FaceOutcome
import faces


def _image_bytes(tone):
    image = Image.new("RGB", (64, 64), color=(tone, tone, tone))
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def test_scan_encoding_uses_fallback_when_native_module_is_missing(monkeypatch):
    monkeypatch.setattr(faces, "face_recognition", None)
    encoding, problem = faces.encode_scan(_image_bytes(160))
    assert problem is None
    assert encoding.shape[0] == FALLBACK_FACE_EDGE * FALLBACK_FACE_EDGE


def test_scan_encoding_rejects_flat_images(monkeypatch):
    monkeypatch.setattr(faces, "face_recognition", None)
    encoding, problem = faces.encode_scan(_image_bytes(0))
    assert encoding is None
    assert problem == FaceOutcome.NO_FACE


def test_fallback_match_picks_the_closest_row():
    unknown = np.array([0.2, 0.2, 0.2], dtype=np.float64)
    rows = [{"id": 1}, {"id": 2}]
    encodings = [
        np.array([0.2, 0.2, 0.22], dtype=np.float64),
        np.array([0.8, 0.8, 0.8], dtype=np.float64),
    ]
    matched = faces._fallback_match_student(unknown, rows, encodings)
    assert matched == rows[0]
