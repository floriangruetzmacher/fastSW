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

#include "online_fastSW.h"
#include <stddef.h>

int fastSW_init(float threshold, int max_seg_length, int n_dimensions, fastSW_handle *h){

    if ((h == NULL) || (n_dimensions < 1) || (n_dimensions > FASTSW_MAX_DIM) ||
        (max_seg_length < 2) || (threshold < 0.0f)) {
        return -1;
    }
    
    h->th = threshold;
    h->maxlength = max_seg_length;
    h->dim = n_dimensions;

    h->initialized = 0;
    h->seg_ts = 0;

    h->Mtt = 0.0f;                                   // Means t^2
    h->t = 0;                                       // last time
    h->n = 0;                                       // current segment length
    h->e = 0.0f;                                     // sum of squared residuals error
    
    
    for(int i=0; i<n_dimensions; i++){
        h->seg_val[i] = 0.0f;
        h->Mss[i] = 0.0f;
        h->Mts[i] = 0.0f;
        h->beta[i] = 0.0f;
        h->ns[i] = 0.0f;
        h->s[i] = 0.0f;
    }
    
    return 0;
}

int update_fastSW_nd(fastSW_handle *h, const float newsample[], int ts, int *out_ts, float out_val[])
{
    if ((h == NULL) || (newsample == NULL) || (out_ts == NULL) || (out_val == NULL)) {
        return -1;
    }

    if (!h->initialized) {
        h->seg_ts = ts;
        *out_ts = ts;
        for (int i = 0; i < h->dim; i++) {
            h->seg_val[i] = newsample[i];
            out_val[i] = newsample[i];
        }
        h->initialized = 1;
        return 1;
    }
    
    int nt = ts - h->seg_ts;
    if (nt <= h->t) {
        return -1;
    }

    float fnt = (float)nt;
    
  
    // updating running variables for new sample
     h->n += 1;
    for (int i = 0; i < h->dim; i++) {
        h->ns[i] = newsample[i] - h->seg_val[i];
        h->beta[i] = h->ns[i] / fnt;
    }

    // calculating new sum of squares error
    h->e = 0.0f;
    for (int i = 0; i < h->dim; i++) {
        h->e += (h->Mss[i] - 2.0f * h->beta[i] * h->Mts[i] + (h->beta[i] * h->beta[i] * h->Mtt)) * (h->n - 1);
    }

    if ((h->e <= h->th) && (h->n <= h->maxlength)) {
        // apply running variables if error <= threshold
        h->Mtt = h->Mtt + ((fnt * fnt) - h->Mtt) / h->n;

        for (int i = 0; i < h->dim; i++) {
            h->Mss[i] = h->Mss[i] + ((h->ns[i] * h->ns[i]) - h->Mss[i]) / h->n;
            h->Mts[i] = h->Mts[i] + ((fnt * h->ns[i]) - h->Mts[i]) / h->n;
            h->s[i] = h->ns[i];
        }

        h->t = nt;
        return 0;
    }

    // compute new segment point for previous sample if error > threshold
    
    int new_seg_ts = h->seg_ts + h->t;
    *out_ts = new_seg_ts;

    for (int i = 0; i < h->dim; i++) {
        float new_anchor_val = h->seg_val[i] + h->s[i];
        out_val[i] = new_anchor_val;
        h->seg_val[i] = new_anchor_val;
    }
    h->seg_ts = new_seg_ts;
    
    // reset new variable, update with current sample
    h->n = 1;
    nt = ts - h->seg_ts;
    fnt = (float)nt;
    h->Mtt = fnt * fnt;
    
    for (int i = 0; i < h->dim; i++) {
        h->ns[i] = newsample[i] - h->seg_val[i];
        h->Mss[i] = h->ns[i] * h->ns[i];
        h->Mts[i] = h->ns[i] * fnt;
        h->s[i] = h->ns[i];
    }
        
    h->t = nt;

    return 1; // report new segment
}

// create last segment if stream is finite
int fastSW_flush(const fastSW_handle *h, int *out_ts, float out_val[])
{
    if ((h == NULL) || (out_ts == NULL) || (out_val == NULL)) {
        return -1;
    }
    if (!h->initialized || h->n == 0) {
        return 0;
    }

    *out_ts = h->seg_ts + h->t;
    for (int i = 0; i < h->dim; i++) {
        out_val[i] = h->seg_val[i] + h->s[i];
    }
    return 1;
}