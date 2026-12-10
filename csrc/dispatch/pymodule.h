// SPDX-License-Identifier: GPL-3.0-only
// The Python module side of _C.so (`from strix import _C`). One
// PYBIND11_MODULE (pymodule.cpp) builds it from a list each translation unit
// adds to at static-init time, so no one edits a shared module definition:
//
//   #include "dispatch/pymodule.h"
//   namespace { void add_registry(pybind11::module_& m) { m.def("select", ...); } }
//   STRIX_PY_REGISTER(add_registry);
//
// The functions run at import, sorted by name (a fixed order whatever the link
// order); two of one name fail the import. Tensors cannot cross pybind here
// (no libtorch_python): anything taking a tensor is an op, torch.ops.strix.*.
#pragma once

#include <pybind11/pybind11.h>

namespace strix::py {

using RegisterFn = void (*)(pybind11::module_&);
// Records `fn` under `name`; returns a dummy for the static initializer.
int add(const char* name, RegisterFn fn);

}  // namespace strix::py

#define STRIX_PY_CONCAT_(a, b) a##b
#define STRIX_PY_CONCAT(a, b) STRIX_PY_CONCAT_(a, b)
#define STRIX_PY_REGISTER(fn)                                                         \
  [[maybe_unused]] static const int STRIX_PY_CONCAT(strix_py_register_, __COUNTER__) = \
      ::strix::py::add(#fn, &(fn))
