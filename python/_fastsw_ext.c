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

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdlib.h>
#include "../online_fastsw.h"  /* Falls dein Header online_fastsw.h heißt, hier anpassen */

typedef struct {
    PyObject_HEAD
    fastSW_handle handle;
    int dim;
    float *in_buf;
    float *out_buf;
} FastSWObject;

static void FastSW_dealloc(FastSWObject *self) {
    free(self->in_buf);
    free(self->out_buf);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static int FastSW_init(FastSWObject *self, PyObject *args, PyObject *kwds) {
    float threshold;
    int max_len;
    int dim = 4;
    static char *kwlist[] = {"threshold", "max_len", "dim", NULL};

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "fi|i", kwlist, &threshold, &max_len, &dim)) {
        return -1;
    }
    if (dim <= 0 || dim > FASTSW_MAX_DIM) {
        PyErr_Format(PyExc_ValueError, "dim must be between 1 and %d (FASTSW_MAX_DIM)", FASTSW_MAX_DIM);
        return -1;
    }

    self->dim = dim;
    self->in_buf = (float *)malloc(sizeof(float) * dim);
    self->out_buf = (float *)malloc(sizeof(float) * dim);
    if (!self->in_buf || !self->out_buf) {
        PyErr_NoMemory();
        return -1;
    }

    if (fastSW_init(threshold, max_len, dim, &self->handle) != 0) {
        PyErr_SetString(PyExc_RuntimeError, "fastSW_init failed");
        return -1;
    }
    return 0;
}

static PyObject *build_segment_tuple(int out_ts, const float *out_val, int dim) {
    PyObject *out_list = PyList_New(dim);
    if (!out_list) return NULL;
    for (int i = 0; i < dim; i++) {
        PyObject *val = PyFloat_FromDouble(out_val[i]);
        if (!val) {
            Py_DECREF(out_list);
            return NULL;
        }
        PyList_SET_ITEM(out_list, i, val);
    }
    return Py_BuildValue("(iN)", out_ts, out_list);
}

/* Einzelnes Sample verarbeiten (Streaming) */
static PyObject *FastSW_update(FastSWObject *self, PyObject *args) {
    PyObject *seq;
    int timestamp;
    if (!PyArg_ParseTuple(args, "Oi", &seq, &timestamp)) {
        return NULL;
    }

    PyObject *fast_seq = PySequence_Fast(seq, "sample must be a sequence");
    if (!fast_seq) return NULL;

    if (PySequence_Fast_GET_SIZE(fast_seq) != self->dim) {
        Py_DECREF(fast_seq);
        PyErr_Format(PyExc_ValueError, "Expected sample of length %d", self->dim);
        return NULL;
    }

    for (int i = 0; i < self->dim; i++) {
        PyObject *item = PySequence_Fast_GET_ITEM(fast_seq, i);
        self->in_buf[i] = (float)PyFloat_AsDouble(item);
        if (PyErr_Occurred()) {
            Py_DECREF(fast_seq);
            return NULL;
        }
    }
    Py_DECREF(fast_seq);

    int out_ts = 0;
    int new_seg = update_fastSW_nd(&self->handle, self->in_buf, timestamp, &out_ts, self->out_buf);

    if (new_seg == 1) {
        return build_segment_tuple(out_ts, self->out_buf, self->dim);
    }
    Py_RETURN_NONE;
}

/* Letztes offenes Segment am Ende eines Streams abschließen */
static PyObject *FastSW_flush_py(FastSWObject *self, PyObject *Py_UNUSED(ignored)) {
    int out_ts = 0;
    int has_seg = fastSW_flush(&self->handle, &out_ts, self->out_buf);
    if (has_seg == 1) {
        return build_segment_tuple(out_ts, self->out_buf, self->dim);
    }
    Py_RETURN_NONE;
}

/* Schnelle Batch-Verarbeitung in C */
static PyObject *FastSW_process_batch(FastSWObject *self, PyObject *args) {
    Py_buffer data_buf, ts_buf;
    int do_flush = 1;
    if (!PyArg_ParseTuple(args, "y*y*|p", &data_buf, &ts_buf, &do_flush)) {
        return NULL;
    }

    size_t n_samples = data_buf.len / (sizeof(float) * self->dim);
    const float *data = (const float *)data_buf.buf;
    const int *timestamps = (const int *)ts_buf.buf;

    PyObject *results = PyList_New(0);
    if (!results) {
        PyBuffer_Release(&data_buf);
        PyBuffer_Release(&ts_buf);
        return NULL;
    }

    int out_ts = 0;
    for (size_t s = 0; s < n_samples; s++) {
        int new_seg = update_fastSW_nd(
            &self->handle,
            data + (s * self->dim),
            timestamps[s],
            &out_ts,
            self->out_buf
        );
        if (new_seg == 1) {
            PyObject *tuple = build_segment_tuple(out_ts, self->out_buf, self->dim);
            if (!tuple) {
                Py_DECREF(results);
                PyBuffer_Release(&data_buf);
                PyBuffer_Release(&ts_buf);
                return NULL;
            }
            PyList_Append(results, tuple);
            Py_DECREF(tuple);
        }
    }

    if (do_flush) {
        int has_seg = fastSW_flush(&self->handle, &out_ts, self->out_buf);
        if (has_seg == 1) {
            PyObject *tuple = build_segment_tuple(out_ts, self->out_buf, self->dim);
            if (!tuple) {
                Py_DECREF(results);
                PyBuffer_Release(&data_buf);
                PyBuffer_Release(&ts_buf);
                return NULL;
            }
            PyList_Append(results, tuple);
            Py_DECREF(tuple);
        }
    }

    PyBuffer_Release(&data_buf);
    PyBuffer_Release(&ts_buf);
    return results;
}

static PyMethodDef FastSW_methods[] = {
    {"update", (PyCFunction)FastSW_update, METH_VARARGS, "Process a single sample."},
    {"flush", (PyCFunction)FastSW_flush_py, METH_NOARGS, "Flush remaining segment."},
    {"_process_batch", (PyCFunction)FastSW_process_batch, METH_VARARGS, "Process contiguous float32 buffer."},
    {NULL}
};

static PyTypeObject FastSWType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "fastsw._fastsw_ext.FastSW",
    .tp_basicsize = sizeof(FastSWObject),
    .tp_itemsize = 0,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = PyType_GenericNew,
    .tp_init = (initproc)FastSW_init,
    .tp_dealloc = (destructor)FastSW_dealloc,
    .tp_methods = FastSW_methods,
};

static PyModuleDef fastswmodule = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_fastsw_ext",
    .m_size = -1,
};

PyMODINIT_FUNC PyInit__fastsw_ext(void) {
    if (PyType_Ready(&FastSWType) < 0) return NULL;
    PyObject *m = PyModule_Create(&fastswmodule);
    if (!m) return NULL;
    Py_INCREF(&FastSWType);
    PyModule_AddObject(m, "FastSW", (PyObject *)&FastSWType);
    return m;
}