// SPDX-License-Identifier: GPL-3.0-only
// Test hooks for csrc/dispatch/common.h, in every build so the tests run
// against the library users get (tests/test_dispatch_common.py,
// tests/test_hot_override.py). Nothing in the plugin calls them.
//
// torch.ops.strix_testing:
//   add_one(x) -> x + 1               CPU and CUDA kernels, a Meta kernel
//   call_add_one(x) -> add_one(x) * 2 calls add_one through an OpHandle, so
//                                     a dispatcher override of add_one shows
//   call_late(x) -> late(x)           an OpHandle on strix_testing::late, an
//                                     op only a test defines (lazy lookup)
//   call_add_one_wrong(x)             an OpHandle with the wrong C++
//                                     signature for add_one (checked at first use)
//   rows_linear(x, w) -> x @ w.T      Meta kernel from the SymInt helpers
// strix._C._testing: the env parsers and getters, three cached variables of
// group "strix_testing", op_registered and mxfp4_use_dequant.
#include <pybind11/stl.h>
#include <torch/library.h>

#include "dispatch/common.h"
#include "dispatch/pymodule.h"

namespace {

using strix::OpHandle;
namespace env = strix::env;

at::Tensor add_one(const at::Tensor& x) { return x + 1; }
at::Tensor add_one_meta(const at::Tensor& x) { return strix::meta::new_empty(x, x.sym_sizes()); }

const OpHandle<at::Tensor(const at::Tensor&)> kAddOne{"strix_testing::add_one"};
const OpHandle<at::Tensor(const at::Tensor&)> kLate{"strix_testing::late"};
const OpHandle<at::Tensor(const at::Tensor&, int64_t)> kAddOneWrong{"strix_testing::add_one"};

at::Tensor call_add_one(const at::Tensor& x) { return kAddOne(x) * 2; }
at::Tensor call_late(const at::Tensor& x) { return kLate(x); }
at::Tensor call_add_one_wrong(const at::Tensor& x) { return kAddOneWrong(x, 1); }

at::Tensor rows_linear(const at::Tensor& x, const at::Tensor& w) { return at::matmul(x, w.t()); }
at::Tensor rows_linear_meta(const at::Tensor& x, const at::Tensor& w) {
  return strix::meta::with_last_dim(x, w.sym_size(0));
}

env::Var<int64_t> kImportRows{"strix_testing", "STRIX_TESTING_IMPORT_ROWS", 64,
                              env::Parse::kStrict, env::When::kImport};
env::Var<int64_t> kFirstRows{"strix_testing", "STRIX_TESTING_FIRST_ROWS", 9,
                             env::Parse::kFallback, env::When::kFirstCall};
env::Var<double> kImportGb{"strix_testing", "STRIX_TESTING_MAX_GB", 12.0, env::Parse::kStrict,
                           env::When::kImport};

env::Parse parse_of(const std::string& p) {
  if (p == "strict") return env::Parse::kStrict;
  if (p == "empty_is_default") return env::Parse::kEmptyIsDefault;
  TORCH_CHECK_VALUE(p == "fallback", "parse must be strict, empty_is_default or fallback, got ",
                    p);
  return env::Parse::kFallback;
}

void add_testing(pybind11::module_& m) {
  auto t = m.def_submodule("_testing", "test hooks of the C++ dispatch layer");
  t.def("parse_int", [](const std::string& s) { return env::parse_int(s); });
  t.def("parse_float", [](const std::string& s) { return env::parse_float(s); });
  t.def("env_int", [](const std::string& name, int64_t def, const std::string& parse) {
    return env::get_int(name.c_str(), def, parse_of(parse));
  });
  t.def("env_float", [](const std::string& name, double def, const std::string& parse) {
    return env::get_float(name.c_str(), def, parse_of(parse));
  });
  t.def("env_names", [](const std::string& var) { return env::names(var.c_str()); });
  t.def("disabled", [](const std::string& op) { return env::disabled(op); });
  t.def("enabled", [](const std::string& op) { return env::enabled(op); });
  t.def("import_rows", [] { return kImportRows.get(); });
  t.def("first_rows", [] { return kFirstRows.get(); });
  t.def("max_gb", [] { return kImportGb.get(); });
  t.def("op_registered", [](const std::string& name, const std::string& overload) {
    return strix::op_registered(name.c_str(), overload.c_str());
  }, pybind11::arg("name"), pybind11::arg("overload") = "");
  t.def("mxfp4_use_dequant", &strix::mxfp4_use_dequant);
}

}  // namespace

STRIX_PY_REGISTER(add_testing);

TORCH_LIBRARY(strix_testing, m) {
  m.def("add_one(Tensor x) -> Tensor");
  m.def("call_add_one(Tensor x) -> Tensor");
  m.def("call_late(Tensor x) -> Tensor");
  m.def("call_add_one_wrong(Tensor x) -> Tensor");
  m.def("rows_linear(Tensor x, Tensor w) -> Tensor");
}

TORCH_LIBRARY_IMPL(strix_testing, CPU, m) {
  m.impl("add_one", &add_one);
  m.impl("rows_linear", &rows_linear);
}

TORCH_LIBRARY_IMPL(strix_testing, CUDA, m) {
  m.impl("add_one", &add_one);
  m.impl("rows_linear", &rows_linear);
}

TORCH_LIBRARY_IMPL(strix_testing, Meta, m) {
  m.impl("add_one", &add_one_meta);
  m.impl("rows_linear", &rows_linear_meta);
}

// The callers run on any backend; the dispatcher picks add_one's kernel.
TORCH_LIBRARY_IMPL(strix_testing, CompositeExplicitAutograd, m) {
  m.impl("call_add_one", &call_add_one);
  m.impl("call_late", &call_late);
  m.impl("call_add_one_wrong", &call_add_one_wrong);
}
