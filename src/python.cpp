#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <krausflow/damping.h>

#include <cstdint>
#include <cstring>

namespace {
struct Buffer {
    Py_buffer view{};
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { PyBuffer_Release(&view); }

    bool get(PyObject* obj, bool write, bool op = false) {
        const bool complex = write || op;
        const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (write ? PyBUF_WRITABLE : 0);
        if (PyObject_GetBuffer(obj, &view, flags) < 0)
            return false;
        if (view.ndim != 1 || view.itemsize != (complex ? 16 : 8) || !view.format ||
            std::strcmp(view.format, complex ? "Zd" : "d") ||
            reinterpret_cast<std::uintptr_t>(view.buf) % alignof(double)) {
            PyErr_SetString(PyExc_ValueError, complex ? "expected an aligned complex128 vector"
                                                      : "expected an aligned float64 vector");
            return false;
        }
        return true;
    }
};

bool disjoint(const Buffer& state, const Buffer& input) {
    const auto a = reinterpret_cast<std::uintptr_t>(state.view.buf);
    const auto b = reinterpret_cast<std::uintptr_t>(input.view.buf);
    if (input.view.len && a < b + input.view.len && b < a + state.view.len) {
        PyErr_SetString(PyExc_ValueError, "state must not overlap inputs");
        return false;
    }
    return true;
}

PyObject* result(int status, uint32_t mask) {
    if (status == KF_OK)
        return PyLong_FromUnsignedLong(mask);
    if (status == KF_ALLOC)
        return PyErr_NoMemory();
    PyErr_SetString(status == KF_STATE      ? PyExc_ArithmeticError
                    : status == KF_INTERNAL ? PyExc_RuntimeError
                                            : PyExc_ValueError,
                    kf_message(status));
    return nullptr;
}

PyObject* damp(PyObject*, PyObject* args) {
    PyObject *input, *random;
    double loss;
    int reference;
    if (!PyArg_ParseTuple(args, "OdOi:damp", &input, &loss, &random, &reference))
        return nullptr;
    Buffer state, draws;
    if (!state.get(input, true) || !draws.get(random, false))
        return nullptr;
    if (!disjoint(state, draws))
        return nullptr;
    uint32_t mask = 0;
    const int status =
        kf_damp(static_cast<double*>(state.view.buf), state.view.len / 16, loss,
                static_cast<const double*>(draws.view.buf), draws.view.len / 8, reference, &mask);
    return result(status, mask);
}

PyObject* damp_sites(PyObject*, PyObject* args) {
    PyObject *input, *probabilities, *random;
    if (!PyArg_ParseTuple(args, "OOO:damp_sites", &input, &probabilities, &random))
        return nullptr;
    Buffer state, losses, draws;
    if (!state.get(input, true) || !losses.get(probabilities, false) || !draws.get(random, false))
        return nullptr;
    if (losses.view.len != draws.view.len) {
        PyErr_SetString(PyExc_ValueError, "expected one draw per loss");
        return nullptr;
    }
    if (!disjoint(state, losses) || !disjoint(state, draws))
        return nullptr;
    uint32_t mask = 0;
    const int status =
        kf_damp_sites(static_cast<double*>(state.view.buf), state.view.len / 16,
                      static_cast<const double*>(losses.view.buf),
                      static_cast<const double*>(draws.view.buf), draws.view.len / 8, &mask);
    return result(status, mask);
}

PyObject* apply(PyObject*, PyObject* args) {
    PyObject *input, *packed, *sizes, *random;
    if (!PyArg_ParseTuple(args, "OOO!O:apply", &input, &packed, &PyTuple_Type, &sizes, &random))
        return nullptr;
    const auto n = PyTuple_GET_SIZE(sizes);
    if (n < 1 || n > KF_MAX_SITES) {
        PyErr_SetString(PyExc_ValueError, "expected 1 to 18 channels");
        return nullptr;
    }
    uint32_t counts[KF_MAX_SITES], labels[KF_MAX_SITES];
    for (Py_ssize_t q = 0; q < n; ++q) {
        auto count = PyLong_AsUnsignedLong(PyTuple_GET_ITEM(sizes, q));
        if (PyErr_Occurred())
            return nullptr;
        if (count > UINT32_MAX) {
            PyErr_SetString(PyExc_OverflowError, "too many operators");
            return nullptr;
        }
        counts[q] = static_cast<uint32_t>(count);
    }
    Buffer state, ops, draws;
    if (!state.get(input, true) || !ops.get(packed, false, true) || !draws.get(random, false))
        return nullptr;
    if (!disjoint(state, ops) || !disjoint(state, draws))
        return nullptr;
    if (ops.view.len % 64 || draws.view.len != 8 * n) {
        PyErr_SetString(PyExc_ValueError, "expected 2x2 operators and one draw per site");
        return nullptr;
    }
    int fused = 0;
    const int status = kf_apply(static_cast<double*>(state.view.buf), state.view.len / 16,
                                static_cast<const double*>(ops.view.buf), ops.view.len / 64, counts,
                                static_cast<const double*>(draws.view.buf), n, labels, &fused);
    if (status != KF_OK)
        return result(status, 0);
    PyObject* values = PyTuple_New(n);
    if (!values)
        return nullptr;
    for (Py_ssize_t q = 0; q < n; ++q) {
        PyObject* item = PyLong_FromUnsignedLong(labels[q]);
        if (!item) {
            Py_DECREF(values);
            return nullptr;
        }
        PyTuple_SET_ITEM(values, q, item);
    }
    return Py_BuildValue("(Ns)", values, fused ? "fused" : "sequential");
}

PyMethodDef methods[] = {
    {"apply", apply, METH_VARARGS, "Sample a layer of independent local Kraus maps."},
    {"damp", damp, METH_VARARGS, "Apply the checked amplitude damping kernel."},
    {"damp_sites", damp_sites, METH_VARARGS, "Sample per-qubit loss probabilities."},
    {nullptr, nullptr, 0, nullptr},
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_native", nullptr, -1, methods};
} // namespace
PyMODINIT_FUNC PyInit__native() {
    return PyModule_Create(&module);
}
