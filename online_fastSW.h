/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2020-2026, University of Rostock, Institute of Applied Microelectronics and Computer Engineering
 * Author: Florian Grützmacher (https://orcid.org/0000-0003-0370-222X)
 *
 * Online Piecewise Linear Approximation (fastSW) for multi-dimensional sensor streams.
 *
 * Reference:
 *   Grützmacher, F., Kempfle, J., Van Laerhoven, K., & Haubelt, C. (2021).
 *   fastSW: Efficient Piecewise Linear Approximation of Quaternion-Based Orientation
 *   Sensor Signals for Motion Capturing with Wearable IMUs. Sensors, 21(15), 5180.
 */

#ifndef ONLINE_FASTSW_H
#define ONLINE_FASTSW_H

#ifndef FASTSW_MAX_DIM
#define FASTSW_MAX_DIM 4
#endif

typedef struct{
    float th;
    int maxlength;
    int dim;

    int initialized;
    int seg_ts;
    float seg_val[FASTSW_MAX_DIM];

    float Mtt; // Mean t^2
    float Mss[FASTSW_MAX_DIM]; // Mean x^2, y^2, z^2, w^2, ...
    float Mts[FASTSW_MAX_DIM]; // Mean tx, ty, tz, tw, t....
    float s[FASTSW_MAX_DIM];
    int t;
    int n;
    float e;
    float beta[FASTSW_MAX_DIM];
    float ns[FASTSW_MAX_DIM];
} fastSW_handle;

int fastSW_init(float threshold, int max_seg_length, int n_dimensions, fastSW_handle *h);
int update_fastSW_nd(fastSW_handle *h, const float newsample[], int ts, int *out_ts, float out_val[]);
int fastSW_flush(const fastSW_handle *h, int *out_ts, float out_val[]);

#endif
