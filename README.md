# fastSW – Online Piecewise Linear Approximation in C & Python
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25390944.svg)](https://doi.org/10.5281/zenodo.25390944)

A lightweight, deterministic C99 implementation of the **fastSW** algorithm for real-time compression of multi-dimensional sensor streams on resource-constrained microcontrollers, accompanied by a Python C-extension wrapper.

## Key Features
- **Exact Subset of Original Samples:** Unlike regression-based PLA algorithms (such as CPLR (*Grützmacher et al., Sensors 2018*), **fastSW** guarantees that all generated segment points are an exact subset of the original input samples (e.g., preserving unity for orientation quaternions) and avoiding extrapolation artifacts.
- **Bounded Segment Error ($L_2^2$ / Sum of Squared Errors):** The `threshold` parameter caps the cumulative sum of squared Euclidean residuals ($E = \sum_{k=1}^{n} \|\mathbf{y}_k - \hat{\mathbf{y}}_k\|_2^2 \le \text{threshold}$) across all dimensions and samples within each segment.
- **$O(1)$ Time & Memory Complexity per Sample:** Incremental running-mean updates eliminate the $O(L)$ window re-evaluation of classical Sliding Window (SW) implementations.
- **Zero Dynamic Allocation:** No `malloc`/`free` calls; state remains inside a compact, self-contained `fastSW_handle` struct.
- **Multi-Stream & Multi-Dimensional:** Run multiple independent sensor streams in parallel (1D scalars, 3D accelerometer/gyroscope vectors, or 4D orientation quaternions). Customizable via `FASTSW_MAX_DIM` (default: `4`).

## Quick Start (C)

```c
#include <stdio.h>
#include "online_fastSW.h"

int main(void)
{
    fastSW_handle stream;
    const float threshold = 0.0001f;
    const int max_seg_len = 100;
    const int dim = 4; // e.g., 4D quaternion stream

    if (fastSW_init(threshold, max_seg_len, dim, &stream) != 0) {
        return -1;
    }

    int out_ts;
    float out_val[4];

    for (int t = 0; t < num_samples; t++) {
        // First sample (t = 0) initializes the anchor and returns 1.
        // Subsequent samples return 1 whenever a new segment point is created.
         int status = update_fastSW_nd(&stream, samples[t], t, &out_ts, out_val);
        if (status == 1) {
            // Emit or store segment point (out_ts, out_val)
        }
    }

    // Flush the final open segment endpoint at the end of a finite stream
    if (fastSW_flush(&stream, &out_ts, out_val) == 1) {
        // Emit or store final segment point (out_ts, out_val)
    }

    return 0;
}
```

## Quick Start (Python)

The Python package wraps the same C99 core for consistent results between offline evaluation in Python and embedded implementation in C.

### Installation
```bash
pip install fastsw
```

### Usage (Batch & Streaming)
```python
import numpy as np
from fastsw import FastSW

# Synthetic 4D unit quaternion stream (shape: N x dim)
quats = np.tile([1.0, 0.0, 0.0, 0.0], (250, 1)).astype(np.float32)

# 1. Batch processing with NumPy arrays
fsw = FastSW(threshold=0.0001, max_len=100, dim=4)
# Optional: pass a 1D integer timestamps array of length N via timestamps=...
seg_timestamps, seg_values = fsw.compress(quats, flush=True)

# 2. Sample-by-sample streaming (mirrors embedded behavior)
fsw_stream = FastSW(threshold=0.0001, max_len=100, dim=4)
ts_list, val_list = [], []

for t, sample in enumerate(quats):
    seg_point = fsw_stream.update(sample, t)
    if seg_point is not None:
        ts_list.append(seg_point[0])
        val_list.append(seg_point[1])

# Flush the final open segment point at the end of a finite stream (optional)
seg_point = fsw_stream.flush()
if seg_point is not None:
    ts_list.append(seg_point[0])
    val_list.append(seg_point[1])

stream_seg_timestamps = np.array(ts_list, dtype=np.int32)
stream_seg_values = np.array(val_list, dtype=np.float32)
```
### Python API Overview
- **`FastSW(threshold, max_len, dim)`:** Initializes an instance (`dim` can be any positive integer; no compile-time limit).
- **`compress(data, timestamps=None, flush=True)`:** Processes an `(N, dim)` NumPy array in C and returns `(seg_timestamps, seg_values)`. `timestamps` must be a 1D integer array of length `N` (defaults to sample indices `0..N-1`).
- **`update(sample, timestamp)` / `flush()`:** Processes a single `dim`-sized sample with an integer `timestamp` and returns `(out_ts, out_val)` whenever a new segment point is created, or `None` otherwise.

> **Note on Multi-Sensor Streams:** Always instantiate separate `FastSW` objects for sensor modalities with different physical units and noise floors (e.g., 3D accelerometer, 3D gyroscope, and 4D orientation quaternions) rather than concatenating them into a single high-dimensional vector.

## Integration (C / Embedded)
Simply copy `online_fastSW.h` and `online_fastSW.c` into your C/C++ project. If you need more than 4 dimensions in a single stream, define `FASTSW_MAX_DIM` before including the header or via compiler flag (`-DFASTSW_MAX_DIM=6`). Conversely, for maximum memory efficiency when processing lower-dimensional streams (such as 1D scalars or 3D vectors), you can reduce `FASTSW_MAX_DIM` (e.g., `-DFASTSW_MAX_DIM=1` or `-DFASTSW_MAX_DIM=3`) to keep the state stored inside `fastSW_handle` as small as possible.

### Zephyr RTOS / nRF Connect SDK (CMake `FetchContent`)
Add the following lines to your application's `CMakeLists.txt` **before** `find_package(Zephyr ...)`:

```cmake
include(FetchContent)
FetchContent_Declare(
    fastsw
    GIT_REPOSITORY https://github.com
    GIT_TAG        v1.0.0
)
FetchContent_MakeAvailable(fastsw)
list(APPEND ZEPHYR_EXTRA_MODULES \${fastsw_SOURCE_DIR})
```

<!--
## Related Algorithms
- **CPLR (Continuous Piecewise Linear Regression):** If your application benefits from noise smoothing via continuous linear regression rather than exact sample interpolation, see the companion CPLR (*Grützmacher et al., Sensors 2018*).
-->

## Citation
If you use **fastSW** in academic work, please cite:

```bibtex
@article{gruetzmacher2021fastsw,
  author  = {Gr{\"u}tzmacher, Florian and Kempfle, Jochen and Van Laerhoven, Kristof and Haubelt, Christian},
  title   = {fastSW: Efficient Piecewise Linear Approximation of Quaternion-Based Orientation Sensor Signals for Motion Capturing with Wearable IMUs},
  journal = {Sensors},
  volume  = {21},
  number  = {15},
  pages   = {5180},
  year    = {2021},
  doi     = {10.3390/s21155180}
}
```

## License
Distributed under the **BSD 3-Clause License**. See `LICENSE` for details.