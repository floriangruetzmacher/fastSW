import re
from pathlib import Path
import numpy as np
import pytest
from fastsw import FastSW

EXPECTED_INDICES = np.array([
    0, 16, 26, 34, 40, 48, 54, 60, 65, 69, 74, 79, 83, 87, 90, 93, 97, 101,
    105, 109, 114, 117, 120, 123, 126, 129, 132, 135, 144, 149, 158, 164, 170,
    181, 201, 212, 222, 230, 237, 243, 249, 253, 258, 263, 267, 271, 274, 277,
    280, 284, 288, 292, 297, 302, 305, 308, 311, 314, 317, 320, 324, 330, 335,
    344, 349, 356, 365, 375, 390, 400, 411, 420, 427, 433, 439, 443, 448, 454,
    458, 462, 465, 468, 471, 475, 479, 483, 487, 492, 495, 498, 501, 504, 507,
    510, 514, 522, 530, 535, 542, 549, 560, 570, 581, 588, 595, 599
], dtype=np.int32)

def load_test_samples() -> np.ndarray:
    header_path = Path(__file__).resolve().parent / "quat_samples.h"
    content = header_path.read_text(encoding="utf-8")
    rows = re.findall(
        r"\{\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)f?\s*,"
        r"\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)f?\s*,"
        r"\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)f?\s*,"
        r"\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)f?\s*\}",
        content,
    )
    assert len(rows) > 0, "No quaternion samples found in quat_samples.h!"
    return np.array(rows, dtype=np.float32)


def test_stream_compression():
    quats = load_test_samples()
    fsw = FastSW(threshold=0.00001, max_len=100, dim=4)

    indices, values = fsw.compress(quats, flush=True)

    np.testing.assert_array_equal(indices, EXPECTED_INDICES)
    assert values.shape == (len(indices), 4)
    np.testing.assert_allclose(values, quats[indices], atol=1e-6)


def test_streaming_matches_batch():
    quats = load_test_samples()

    fsw_batch = FastSW(threshold=0.00001, max_len=100, dim=4)
    b_idx, b_val = fsw_batch.compress(quats, flush=True)

    fsw_stream = FastSW(threshold=0.00001, max_len=100, dim=4)
    s_idx, s_val = [], []
    for t, q in enumerate(quats):
        res = fsw_stream.update(q, t)
        if res is not None:
            s_idx.append(res[0])
            s_val.append(res[1])

    last = fsw_stream.flush()
    if last is not None:
        s_idx.append(last[0])
        s_val.append(last[1])

    np.testing.assert_array_equal(b_idx, np.array(s_idx, dtype=np.int32))
    np.testing.assert_allclose(b_val, np.array(s_val, dtype=np.float32), atol=1e-6)

def test_invalid_dimension():
    with pytest.raises(ValueError):
        FastSW(threshold=1e-4, max_len=50, dim=5)