import numpy as np
from ._fastsw_ext import FastSW as _CFastSW

class FastSW:
    """Online Piecewise Linear Approximation (fastSW) for multi-dimensional sensor streams."""

    def __init__(self, threshold: float = 1e-5, max_len: int = 100, dim: int = 4):
        self.dim = dim
        self._core = _CFastSW(threshold=threshold, max_len=max_len, dim=dim)

    def update(self, sample, timestamp: int):
        """Process a single sample. Returns (out_ts, out_val) or None."""
        return self._core.update(sample, int(timestamp))

    def flush(self):
        """Flush the remaining open segment at the end of a stream. Returns (out_ts, out_val) or None."""
        return self._core.flush()

    def compress(self, data: np.ndarray, timestamps: np.ndarray | None = None, flush: bool = True):
        """
        Process an (N, dim) NumPy array at once.
        Returns (out_timestamps, out_values) as NumPy arrays.
        """
        arr = np.ascontiguousarray(data, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"Expected array of shape (N, {self.dim}), got {arr.shape}")

        if timestamps is None:
            ts = np.arange(arr.shape[0], dtype=np.int32)
        else:
            ts = np.ascontiguousarray(timestamps, dtype=np.int32)
            if ts.shape != (arr.shape[0],):
                raise ValueError("timestamps must have length N")

        raw_segments = self._core._process_batch(memoryview(arr), memoryview(ts), flush)

        if not raw_segments:
            return np.empty((0,), dtype=np.int32), np.empty((0, self.dim), dtype=np.float32)

        indices = np.array([s[0] for s in raw_segments], dtype=np.int32)
        values = np.array([s[1] for s in raw_segments], dtype=np.float32)
        return indices, values