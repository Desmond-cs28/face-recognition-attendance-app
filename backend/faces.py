"""Detect a face and compare it with the registry encodings."""

from io import BytesIO

import numpy as np
from PIL import Image

from constants import (
    FACE_COUNT_NONE,
    FACE_ENCODING_LENGTH,
    FACE_MATCH_TOLERANCE,
    FALLBACK_FACE_EDGE,
    FALLBACK_MATCH_DISTANCE,
    FaceOutcome,
    JPEG_QUALITY,
    MAX_FACES_IN_PORTRAIT,
    MAX_FRAME_EDGE,
    PORTRAIT_EDGE,
    THUMB_EDGE,
)

try:
    import face_recognition
except Exception:  # pragma: no cover - exercised in environments without dlib
    face_recognition = None


def _open_image(image_bytes):
    image = Image.open(BytesIO(image_bytes))
    image = image.convert("RGB")
    image.thumbnail((MAX_FRAME_EDGE, MAX_FRAME_EDGE))
    return image


def _largest(locations):
    def area(location):
        top, right, bottom, left = location
        return (bottom - top) * (right - left)

    return max(locations, key=area)


def _encoding_from_image(image, require_single):
    if face_recognition is None:
        return _fallback_encoding(image)
    frame = np.array(image)
    locations = face_recognition.face_locations(frame)
    count = len(locations)
    if count == FACE_COUNT_NONE:
        return None, FaceOutcome.NO_FACE
    if require_single and count > MAX_FACES_IN_PORTRAIT:
        return None, FaceOutcome.MANY_FACES
    chosen = _largest(locations)
    encodings = face_recognition.face_encodings(frame, [chosen])
    if not encodings:
        return None, FaceOutcome.NO_FACE
    encoding = np.asarray(encodings[0], dtype=np.float64)
    if encoding.shape[0] != FACE_ENCODING_LENGTH:
        return None, FaceOutcome.NO_FACE
    return encoding, None


def _fallback_encoding(image):
    # Fallback for environments where dlib/face_recognition is unavailable.
    grayscale = image.convert("L").resize((FALLBACK_FACE_EDGE, FALLBACK_FACE_EDGE))
    values = np.asarray(grayscale, dtype=np.float64) / 255.0
    centred = values - np.mean(values)
    norm = np.linalg.norm(centred)
    if norm == FACE_COUNT_NONE:
        return None, FaceOutcome.NO_FACE
    encoding = (centred / norm).reshape(-1)
    return encoding, None


def encode_scan(image_bytes):
    return _encoding_from_image(_open_image(image_bytes), require_single=False)


def encode_portrait(image_bytes):
    return _encoding_from_image(_open_image(image_bytes), require_single=True)


def encoding_bytes(encoding):
    return np.asarray(encoding, dtype=np.float64).tobytes()


def encoding_from_blob(blob):
    values = np.frombuffer(blob, dtype=np.float64)
    return np.array(values, copy=True)


def match_student(unknown, rows, encodings):
    if not encodings:
        return None
    if face_recognition is None:
        return _fallback_match_student(unknown, rows, encodings)

    known_values = []
    known_rows = []
    for row, encoding in zip(rows, encodings):
        if encoding.shape[0] == FACE_ENCODING_LENGTH and unknown.shape[0] == FACE_ENCODING_LENGTH:
            known_values.append(encoding)
            known_rows.append(row)
    if not known_values:
        return _fallback_match_student(unknown, rows, encodings)

    matches = face_recognition.compare_faces(
        known_values,
        unknown,
        tolerance=FACE_MATCH_TOLERANCE,
    )
    distances = face_recognition.face_distance(known_values, unknown)
    best_index = int(np.argmin(distances))
    if not matches[best_index]:
        return None
    return known_rows[best_index]


def _fallback_match_student(unknown, rows, encodings):
    best_distance = None
    best_row = None
    for row, encoding in zip(rows, encodings):
        if encoding.shape != unknown.shape:
            continue
        distance = float(np.linalg.norm(encoding - unknown))
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_row = row
    if best_distance is None:
        return None
    if best_distance > FALLBACK_MATCH_DISTANCE:
        return None
    return best_row


def jpeg_data_url(path, edge, prefix):
    image = Image.open(path).convert("RGB")
    image.thumbnail((edge, edge))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    import base64

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return prefix + encoded


def save_jpeg(image_bytes, path):
    image = _open_image(image_bytes)
    image.thumbnail((PORTRAIT_EDGE * 2, PORTRAIT_EDGE * 2))
    image.save(path, format="JPEG", quality=JPEG_QUALITY)


def thumb_edge():
    return THUMB_EDGE


def portrait_edge():
    return PORTRAIT_EDGE
