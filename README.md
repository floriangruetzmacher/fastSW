# fastSW – Online Piecewise Linear Approximation in C

A lightweight, deterministic C99 implementation of the **fastSW** algorithm for real-time compression of multi-dimensional sensor streams on resource-constrained microcontrollers.

## Key Features
- **Exact Subset of Original Samples:** Unlike regression-based PLA algorithms (such as CPLR (*Grützmacher et al., Sensors 2018*), **fastSW** guarantees that all generated segment points are an exact subset of the original input samples (e.g., preserving unity for orientation quaternions) and avoiding extrapolation artifacts.
- **Bounded Segment Error ($L_2^2$ / Sum of Squared Errors):** The `threshold` parameter caps the cumulative sum of squared Euclidean residuals ($E = \sum_{k=1}^{n} \|\mathbf{y}_k - \hat{\mathbf{y}}_k\|_2^2 \le \text{threshold}$) across all dimensions and samples within each segment.
- **$O(1)$ Time & Memory Complexity per Sample:** Incremental running-mean updates eliminate the $O(L)$ window re-evaluation of classical Sliding Window (SW) implementations.
- **Zero Dynamic Allocation:** No `malloc`/`free` calls; state remains inside a compact, self-contained `fastSW_handle` struct.
- **Multi-Stream & Multi-Dimensional:** Run multiple independent sensor streams in parallel (1D scalars, 3D accelerometer/gyroscope vectors, or 4D orientation quaternions). Customizable via `FASTSW_MAX_DIM` (default: `4`).

## Quick Start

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
            // Emit or store segment vertex (out_ts, out_val)
        }
    }

    // Flush the final open segment endpoint at the end of a finite stream
    if (fastSW_flush(&stream, &out_ts, out_val) == 1) {
        // Emit or store final vertex (out_ts, out_val)
    }

    return 0;
}
```

## Integration
Simply copy `online_fastSW.h` and `online_fastSW.c` into your C/C++ project. If you need more than 4 dimensions in a single stream, define `FASTSW_MAX_DIM` before including the header or via compiler flag (`-DFASTSW_MAX_DIM=6`). Conversely, for maximum memory efficiency when processing lower-dimensional streams (such as 1D scalars or 3D vectors), you can reduce `FASTSW_MAX_DIM` (e.g., `-DFASTSW_MAX_DIM=1` or `-DFASTSW_MAX_DIM=3`) to keep the state stored inside `fastSW_handle` as small as possible.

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