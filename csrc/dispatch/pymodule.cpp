// SPDX-License-Identifier: GPL-3.0-only
// PYBIND11_MODULE(_C): the module `from strix import _C` imports (the import
// also runs every TORCH_LIBRARY registration of _C.so). Its contents come
// from STRIX_PY_REGISTER (pymodule.h).
#include "dispatch/pymodule.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dispatch/common.h"

namespace strix::py {
namespace {

std::vector<std::pair<std::string, RegisterFn>>& registrars() {
  static std::vector<std::pair<std::string, RegisterFn>> r;
  return r;
}
std::mutex& registrars_mu() {
  static std::mutex mu;
  return mu;
}

}  // namespace

int add(const char* name, RegisterFn fn) {
  std::lock_guard<std::mutex> lock(registrars_mu());
  registrars().emplace_back(name, fn);
  return 0;
}

}  // namespace strix::py

PYBIND11_MODULE(_C, m) {
  m.doc() = "libstrix: gfx1151 kernels (torch.ops.strix) and the dispatch layer's Python API";
  m.attr("ABI_VERSION") = STRIX_ABI_VERSION;
  m.attr("BUILD_ID") = strix::build_id();
  std::vector<std::pair<std::string, strix::py::RegisterFn>> regs;
  {
    std::lock_guard<std::mutex> lock(strix::py::registrars_mu());
    regs = strix::py::registrars();
  }
  std::sort(regs.begin(), regs.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  for (size_t i = 1; i < regs.size(); ++i) {
    if (regs[i].first == regs[i - 1].first)
      throw std::runtime_error("strix._C: two STRIX_PY_REGISTER functions named " +
                               regs[i].first);
  }
  for (const auto& r : regs) r.second(m);
}
