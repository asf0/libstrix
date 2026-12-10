// SPDX-License-Identifier: GPL-3.0-only
// csrc/dispatch/common.h, and the ops every build has: abi_version, build_id,
// dispatch_init, pack_w8_rows, w8a8_scales and its cache counters.
#include "dispatch/common.h"

#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <dlfcn.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <list>
#include <locale.h>
#include <unordered_map>
#include <vector>

namespace strix {

// ---- environment ----------------------------------------------------------
namespace env {
namespace {

// Whitespace in the ASCII range as Python sees it: int() and float() skip
// Py_ISSPACE (\t \n \v \f \r and the space); str.strip() also strips
// 0x1c-0x1f (str.isspace).
bool num_space(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
bool str_space(char c) { return num_space(c) || (c >= 0x1c && c <= 0x1f); }

template <bool (*Space)(char)>
std::string_view strip(std::string_view s) {
  while (!s.empty() && Space(s.front())) s.remove_prefix(1);
  while (!s.empty() && Space(s.back())) s.remove_suffix(1);
  return s;
}

bool digit(char c) { return c >= '0' && c <= '9'; }

// Appends the digits of `s` from `i` (digit, then `_`? digit ...) to `out`;
// returns the index after them, or npos when an `_` is not between digits.
// No digit at `i` returns `i`.
size_t digits(std::string_view s, size_t i, std::string& out) {
  if (i >= s.size() || !digit(s[i])) return i;
  while (i < s.size()) {
    if (digit(s[i])) {
      out.push_back(s[i++]);
    } else if (s[i] == '_' && i + 1 < s.size() && digit(s[i + 1])) {
      ++i;
    } else {
      break;
    }
  }
  if (i < s.size() && s[i] == '_') return std::string_view::npos;
  return i;
}

bool iequals(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    char x = a[i];
    if (x >= 'A' && x <= 'Z') x = static_cast<char>(x - 'A' + 'a');
    if (x != b[i]) return false;
  }
  return true;
}

std::vector<VarBase*>& vars() {
  static std::vector<VarBase*> v;
  return v;
}
std::mutex& vars_mu() {
  static std::mutex mu;
  return mu;
}

}  // namespace

std::optional<std::string> raw(const char* name) {
  const char* v = std::getenv(name);
  if (v == nullptr) return std::nullopt;
  return std::string(v);
}

std::optional<int64_t> parse_int(std::string_view s) {
  s = strip<num_space>(s);
  bool neg = false;
  if (!s.empty() && (s[0] == '+' || s[0] == '-')) {
    neg = s[0] == '-';
    s.remove_prefix(1);
  }
  std::string ds;
  if (digits(s, 0, ds) != s.size() || ds.empty()) return std::nullopt;
  // |value| <= 2^63 - 1, or 2^63 when negative.
  const uint64_t limit = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + (neg ? 1 : 0);
  uint64_t v = 0;
  for (char c : ds) {
    const uint64_t d = static_cast<uint64_t>(c - '0');
    if (v > (limit - d) / 10) return std::nullopt;
    v = v * 10 + d;
  }
  if (neg) return v == limit ? std::numeric_limits<int64_t>::min() : -static_cast<int64_t>(v);
  return static_cast<int64_t>(v);
}

std::optional<double> parse_float(std::string_view s) {
  s = strip<num_space>(s);
  std::string t;
  size_t i = 0;
  if (!s.empty() && (s[0] == '+' || s[0] == '-')) t.push_back(s[i++]);
  const std::string_view rest = s.substr(i);
  if (iequals(rest, "inf") || iequals(rest, "infinity")) {
    return t == "-" ? -std::numeric_limits<double>::infinity()
                    : std::numeric_limits<double>::infinity();
  }
  if (iequals(rest, "nan")) return std::numeric_limits<double>::quiet_NaN();
  // digitpart ["." [digitpart]] | "." digitpart, then [e [sign] digitpart]
  const size_t int_start = t.size();
  size_t j = digits(s, i, t);
  if (j == std::string_view::npos) return std::nullopt;
  bool have = t.size() > int_start;
  if (j < s.size() && s[j] == '.') {
    t.push_back('.');
    const size_t frac_start = t.size();
    j = digits(s, j + 1, t);
    if (j == std::string_view::npos) return std::nullopt;
    have = have || t.size() > frac_start;
  }
  if (!have) return std::nullopt;
  if (j < s.size() && (s[j] == 'e' || s[j] == 'E')) {
    t.push_back('e');
    ++j;
    if (j < s.size() && (s[j] == '+' || s[j] == '-')) t.push_back(s[j++]);
    const size_t exp_start = t.size();
    j = digits(s, j, t);
    if (j == std::string_view::npos || t.size() == exp_start) return std::nullopt;
  }
  if (j != s.size()) return std::nullopt;
  // strtod in the C locale (the process locale may use another decimal
  // point); out-of-range values give +-inf or 0, as Python's float() does.
  static const locale_t c_locale = newlocale(LC_ALL_MASK, "C", static_cast<locale_t>(0));
  return strtod_l(t.c_str(), nullptr, c_locale);
}

int64_t get_int(const char* name, int64_t def, Parse parse) {
  const auto v = raw(name);
  if (!v || (parse != Parse::kStrict && v->empty())) return def;
  if (const auto x = parse_int(*v)) return *x;
  TORCH_CHECK_VALUE(parse == Parse::kFallback, "invalid literal for int() with base 10: '", *v,
                    "' (environment variable ", name, ")");
  return def;
}

double get_float(const char* name, double def, Parse parse) {
  const auto v = raw(name);
  if (!v || (parse != Parse::kStrict && v->empty())) return def;
  if (const auto x = parse_float(*v)) return *x;
  TORCH_CHECK_VALUE(parse == Parse::kFallback, "could not convert string to float: '", *v,
                    "' (environment variable ", name, ")");
  return def;
}

std::set<std::string> names(const char* var) {
  std::set<std::string> out;
  const auto v = raw(var);
  if (!v) return out;
  std::string_view s(*v);
  while (true) {
    const size_t comma = s.find(',');
    const std::string_view part = strip<str_space>(s.substr(0, comma));
    if (!part.empty()) out.emplace(part);
    if (comma == std::string_view::npos) break;
    s.remove_prefix(comma + 1);
  }
  return out;
}

bool has_name(const char* var, std::string_view target, bool allow_all) {
  const char* p = std::getenv(var);
  if (!p || !*p) return false;
  std::string_view s(p);
  while (true) {
    const size_t comma = s.find(',');
    const std::string_view part = strip<str_space>(s.substr(0, comma));
    if (!part.empty() && (part == target || (allow_all && part == "all"))) return true;
    if (comma == std::string_view::npos) break;
    s.remove_prefix(comma + 1);
  }
  return false;
}

bool disabled(std::string_view op) { return has_name("STRIX_DISABLE", op, /*allow_all=*/true); }

bool enabled(std::string_view op) { return has_name("STRIX_ENABLE", op, /*allow_all=*/false); }

VarBase::VarBase(const char* group, const char* name, When when)
    : group_(group), name_(name), when_(when) {
  std::lock_guard<std::mutex> lock(vars_mu());
  vars().push_back(this);
}

int64_t init(std::string_view group) {
  std::vector<VarBase*> todo;
  {
    std::lock_guard<std::mutex> lock(vars_mu());
    for (VarBase* v : vars())
      if (group.empty() || group == v->group()) todo.push_back(v);
  }
  for (VarBase* v : todo) {
    if (v->when() == When::kImport)
      v->refresh();
    else
      v->reset();
  }
  return static_cast<int64_t>(todo.size());
}

}  // namespace env

bool op_registered(const char* name, const char* overload) {
  return c10::Dispatcher::singleton().findSchema({name, overload}).has_value();
}

// ---- pack_w8_rows -----------------------------------------------------------
at::Tensor pack_w8_rows(const at::Tensor& unpacked) {
  TORCH_CHECK_VALUE(unpacked.dim() == 2, "pack_w8_rows: expected a 2-D [N, K] tensor, got ",
                    unpacked.dim(), "-D");
  const int64_t n = unpacked.size(0), k = unpacked.size(1);
  at::Tensor w_u8 = at::bitwise_and(unpacked, 0xFF).to(at::kByte);
  if (k % kWeightCliffBytes) return w_u8.contiguous();
  at::Tensor buf = at::empty({n, k + kStridePadBytes}, w_u8.options().dtype(at::kByte));
  at::Tensor out = buf.slice(1, 0, k);
  out.copy_(w_u8);
  return out;
}

// ---- w8a8_scales and its cache ---------------------------------------------
namespace {

// linear._W8A8_PREP: an insertion-ordered map (a Python dict) from the weight
// to (weak reference, scales). Python keys on id(w_q) and checks the weakref
// still points at w_q; here the key is the TensorImpl address and the weak
// reference pins that address while the entry lives, so a live entry under
// a key is always the same tensor. As in the dict, updating a key keeps its
// position, and an insert at the limit first drops the oldest key.
// Whether the current CUDA/HIP stream for `device` is capturing a graph.
// Resolved lazily via dlsym so dispatch-only CPU builds need no HIP headers.
bool is_stream_capturing(const at::Device& device) {
  if (!device.is_cuda()) return false;
  using Fn = int (*)(void*, int*);
  static Fn fn = reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "hipStreamIsCapturing"));
  if (!fn) return false;
  const auto* g = c10::impl::getDeviceGuardImpl(c10::DeviceType::CUDA);
  if (!g) return false;
  int status = 0;
  return fn(g->getStream(g->getDevice()).native_handle(), &status) == 0 && status != 0;
}

class PrepCache {
 public:
  struct Key {
    const c10::TensorImpl* w_q;
    const c10::TensorImpl* w_s;
    int64_t group_size;
    bool operator==(const Key& o) const {
      return w_q == o.w_q && w_s == o.w_s && group_size == o.group_size;
    }
  };
  struct KeyHash {
    size_t operator()(const Key& k) const {
      size_t h = std::hash<const void*>{}(k.w_q);
      h ^= std::hash<const void*>{}(k.w_s) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h ^= std::hash<int64_t>{}(k.group_size) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      return h;
    }
  };

  std::optional<at::Tensor> find(const at::Tensor& w, const at::Tensor& ws, int64_t group_size) {
    const Key key{w.unsafeGetTensorImpl(), ws.unsafeGetTensorImpl(), group_size};
    auto it = index_.find(key);
    if (it != index_.end()) {
      if (!it->second->ref_q.expired() && !it->second->ref_s.expired()) {
        ++hits_;
        return it->second->scales;
      }
      // Drop expired entry immediately so its GPU scales tensor is freed.
      order_.erase(it->second);
      index_.erase(it);
    }
    ++misses_;
    return std::nullopt;
  }
  void put(const at::Tensor& w, const at::Tensor& ws, int64_t group_size, at::Tensor scales) {
    // Opportunistically reap expired entries from the front before evicting live ones.
    while (!order_.empty() &&
           (order_.front().ref_q.expired() || order_.front().ref_s.expired())) {
      index_.erase(order_.front().key);
      order_.pop_front();
    }
    const Key key{w.unsafeGetTensorImpl(), ws.unsafeGetTensorImpl(), group_size};
    auto it = index_.find(key);
    if (it == index_.end() && order_.size() >= static_cast<size_t>(kW8A8PrepMaxEntries)) {
      index_.erase(order_.front().key);
      order_.pop_front();
    }
    Entry e{key, c10::weak_intrusive_ptr<c10::TensorImpl>(w.getIntrusivePtr()),
            c10::weak_intrusive_ptr<c10::TensorImpl>(ws.getIntrusivePtr()), std::move(scales)};
    if (it != index_.end()) {
      *it->second = std::move(e);
    } else {
      order_.push_back(std::move(e));
      index_.emplace(key, std::prev(order_.end()));
    }
  }
  std::vector<int64_t> info(bool clear) {
    std::vector<int64_t> r{hits_, misses_, static_cast<int64_t>(order_.size())};
    if (clear) {
      index_.clear();
      order_.clear();
      hits_ = misses_ = 0;
    }
    return r;
  }
  std::mutex mu;

 private:
  struct Entry {
    Key key;
    c10::weak_intrusive_ptr<c10::TensorImpl> ref_q;
    c10::weak_intrusive_ptr<c10::TensorImpl> ref_s;
    at::Tensor scales;
  };
  std::list<Entry> order_;
  std::unordered_map<Key, std::list<Entry>::iterator, KeyHash> index_;
  int64_t hits_ = 0, misses_ = 0;
};

PrepCache& prep_cache() {
  static PrepCache* c = new PrepCache();  // never destroyed: no teardown-order issues
  return *c;
}

int64_t py_floordiv(int64_t a, int64_t b) {
  const int64_t q = a / b;
  return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}

}  // namespace

std::optional<at::Tensor> w8a8_scales(const at::Tensor& w_q, const at::Tensor& w_s,
                                      int64_t group_size, std::optional<int64_t> k_opt,
                                      c10::ArrayRef<int64_t> groups) {
  const int64_t n = w_q.size(0);
  const int64_t k = k_opt.has_value() ? *k_opt : w_q.size(1);
  if (group_size == 0) {
    if (w_s.numel() != n) return std::nullopt;
  } else if (std::find(groups.begin(), groups.end(), group_size) == groups.end() ||
             !(w_s.dim() == 2 && w_s.size(0) == n &&
               w_s.size(1) == py_floordiv(k, group_size))) {
    return std::nullopt;
  }
  if (k % kW8A8GroupSize) return std::nullopt;
  PrepCache& cache = prep_cache();
  std::lock_guard<std::mutex> lock(cache.mu);
  if (auto hit = cache.find(w_q, w_s, group_size)) return hit;
  at::Tensor s = group_size == 0 ? w_s.reshape(-1).to(at::kFloat).contiguous()
                                 : w_s.to(at::kFloat).t().contiguous();
  // Never store a tensor allocated from a CUDA graph's private memory pool in
  // the process-wide cache.
  if (!is_stream_capturing(w_q.device())) cache.put(w_q, w_s, group_size, s);
  return s;
}

std::vector<int64_t> w8a8_scales_cache(bool clear) {
  PrepCache& cache = prep_cache();
  std::lock_guard<std::mutex> lock(cache.mu);
  return cache.info(clear);
}

namespace {

std::optional<at::Tensor> w8a8_scales_op(const at::Tensor& w_q, const at::Tensor& w_s,
                                         int64_t group_size, std::optional<int64_t> k,
                                         c10::IntArrayRef groups) {
  return w8a8_scales(w_q, w_s, group_size, k, groups);
}

}  // namespace
}  // namespace strix

TORCH_LIBRARY_FRAGMENT(strix, m) {
  m.def("abi_version() -> int", []() -> int64_t { return STRIX_ABI_VERSION; });
  m.def("build_id() -> str", []() -> std::string { return strix::build_id(); });
  m.def("dispatch_init(str group=\"\") -> int",
        [](c10::string_view group) -> int64_t { return strix::env::init(group); });
  m.def("pack_w8_rows(Tensor unpacked) -> Tensor");
  m.def(
      "w8a8_scales(Tensor w_q, Tensor w_s, int group_size, int? k=None, int[] groups=[128]) "
      "-> Tensor?");
  m.def("w8a8_scales_cache(bool clear=False) -> int[]",
        [](bool clear) { return strix::w8a8_scales_cache(clear); });
}

// Every backend, Meta included: the helpers are plain ATen calls.
TORCH_LIBRARY_IMPL(strix, CompositeExplicitAutograd, m) {
  m.impl("pack_w8_rows", &strix::pack_w8_rows);
  m.impl("w8a8_scales", &strix::w8a8_scales_op);
}
