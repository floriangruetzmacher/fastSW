import re
from pathlib import Path
import numpy as np
import pytest
from fastsw import FastSW

def load_bhi360_samples() -> np.ndarray:
    header_path = Path(__file__).resolve().parent.parent / "quat_samples.h"
    content = header_path.read_text(encoding="utf-8")
    # Extrahiert alle 4er-Tupel wie { 0.123f, -0.456f, 0.789f, 0.012f }
    rows = re.findall(
        r"\{\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)f?\s*,"
        r"\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)f?\s*,"
        r"\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)f?\s*,"
        r"\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)f?\s*\}",
        content,
    )
    assert len(rows) > 0, "No quaternion samples found in quat_samples.h!"
    return np.array(rows, dtype=np.float32)

def test_bhi360_stream_compression():
    quats = load_bhi360_samples()
    # Exakt die Parameter aus deinem nRF-Benchmark:
    fsw = FastSW(threshold=0.00001, max_len=100, dim=4)

    indices, values = fsw.compress(quats, flush=True)

    assert len(indices) > 0
    assert len(indices) <= len(quats)
    assert values.shape == (len(indices), 4)
    # Prüfen, ob die ausgegebenen Segmentpunkte echte Originalsamples sind (POS-Eigenschaft)
    np.testing.assert_allclose(values, quats[indices], atol=1e-6)

def test_streaming_matches_batch_on_bhi360():
    quats = load_bhi360_samples()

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