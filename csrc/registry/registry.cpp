// SPDX-License-Identifier: GPL-3.0-only
// The kernel registry matcher (see registry.h). The table is
// registry_table.inc, written at build time by gen_table.py.
#include "registry/registry.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <unordered_map>

namespace strix::registry {

// ---- values -----------------------------------------------------------------

namespace {

bool is_numeric(const Value& v) {
  using K = Value::Kind;
  return v.kind == K::kBool || v.kind == K::kInt || v.kind == K::kBigInt || v.kind == K::kFloat;
}

// Python: float == int is exact, not a conversion of the int to a float.
bool float_equals_int(double f, int64_t i) {
  if (!std::isfinite(f) || f != std::floor(f)) return false;
  if (f >= 9223372036854775808.0 || f < -9223372036854775808.0) return false;
  return static_cast<int64_t>(f) == i;
}

// |digits| % m for the decimal digits of an int outside int64 (sign allowed).
uint64_t big_mod(const std::string& digits, uint64_t m) {
  unsigned __int128 r = 0;
  for (char c : digits) {
    if (c < '0' || c > '9') continue;
    r = (r * 10 + static_cast<unsigned>(c - '0')) % m;
  }
  return static_cast<uint64_t>(r);
}

// Python's repr(float): shortest digits that round-trip, positional notation
// for decimal exponents -4..15, else d.ddde+XX with at least two exponent digits.
std::string float_repr(double v) {
  if (std::isnan(v)) return "nan";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  char buf[64];
  auto res = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::scientific);
  std::string sci(buf, res.ptr);  // [-]d[.ddd]e[+-]XX
  const bool neg = sci[0] == '-';
  if (neg) sci.erase(0, 1);
  const size_t e = sci.find('e');
  std::string digits;
  for (size_t k = 0; k < e; ++k)
    if (sci[k] != '.') digits += sci[k];
  const int exp10 = std::stoi(sci.substr(e + 1));
  std::string out;
  if (exp10 >= -4 && exp10 < 16) {
    if (exp10 < 0) {
      out = "0." + std::string(static_cast<size_t>(-exp10 - 1), '0') + digits;
    } else if (static_cast<int>(digits.size()) <= exp10 + 1) {
      out = digits + std::string(static_cast<size_t>(exp10 + 1) - digits.size(), '0') + ".0";
    } else {
      out = digits.substr(0, static_cast<size_t>(exp10) + 1) + "." +
            digits.substr(static_cast<size_t>(exp10) + 1);
    }
  } else {
    out = digits.substr(0, 1);
    if (digits.size() > 1) out += "." + digits.substr(1);
    char eb[16];
    std::snprintf(eb, sizeof eb, "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
    out += eb;
  }
  return neg ? "-" + out : out;
}

}  // namespace

bool covers(const Range& r, const Value& got) {
  using K = Value::Kind;
  if (got.kind != K::kInt && got.kind != K::kBigInt) return false;  // bool is not an int here
  const bool big = got.kind == K::kBigInt;
  const bool big_neg = big && !got.s.empty() && got.s[0] == '-';
  // Python's order: lo, then multiple, then hi.
  if (r.lo && (big ? big_neg : got.i < *r.lo)) return false;
  if (r.multiple) {
    const int64_t m = *r.multiple;
    if (m == 0) throw ZeroDivision();
    const uint64_t um = m < 0 ? 0 - static_cast<uint64_t>(m) : static_cast<uint64_t>(m);
    const bool divisible = big ? big_mod(got.s, um) == 0
                               : (m == -1 ? true : got.i % m == 0);
    if (!divisible) return false;
  }
  if (r.hi && (big ? !big_neg : got.i > *r.hi)) return false;
  return true;
}

std::string to_string(const Range& r) {
  std::string bound;
  if (r.lo && r.hi) {
    bound = "in " + std::to_string(*r.lo) + ".." + std::to_string(*r.hi);
  } else if (r.lo) {
    bound = ">= " + std::to_string(*r.lo);
  } else if (r.hi) {
    bound = "<= " + std::to_string(*r.hi);
  } else {
    bound = "any";
  }
  return r.multiple ? bound + ", multiple of " + std::to_string(*r.multiple) : bound;
}

bool equal(const Value& a, const Value& b) {
  using K = Value::Kind;
  if (a.kind == K::kNone || b.kind == K::kNone) return a.kind == b.kind;
  if (a.kind == K::kStr || b.kind == K::kStr) return a.kind == b.kind && a.s == b.s;
  if (!is_numeric(a) || !is_numeric(b)) return false;
  if (a.kind == K::kBigInt || b.kind == K::kBigInt)
    return a.kind == b.kind && a.s == b.s;  // outside int64: only another big int, same digits
  auto as_int = [](const Value& v) { return v.kind == K::kBool ? static_cast<int64_t>(v.b) : v.i; };
  if (a.kind == K::kFloat && b.kind == K::kFloat) return a.f == b.f;
  if (a.kind == K::kFloat) return float_equals_int(a.f, as_int(b));
  if (b.kind == K::kFloat) return float_equals_int(b.f, as_int(a));
  return as_int(a) == as_int(b);
}

std::string py_str(const Value& v) {
  using K = Value::Kind;
  switch (v.kind) {
    case K::kNone: return "None";
    case K::kBool: return v.b ? "True" : "False";
    case K::kInt: return std::to_string(v.i);
    case K::kBigInt:
    case K::kStr: return v.s;
    case K::kFloat: return float_repr(v.f);
    case K::kRange: return to_string(v.range);
    default: return "<table value>";
  }
}

Value norm(Value v) {
  // torch's own spellings of the dtypes the table names (torch.half and
  // torch.float are aliases of float16 and float32).
  static constexpr std::pair<std::string_view, const char*> kDtypes[] = {
      {"bfloat16", "bf16"}, {"float16", "fp16"}, {"half", "fp16"},
      {"float32", "fp32"},  {"float", "fp32"},   {"float8_e4m3fn", "fp8_e4m3"},
      {"int8", "int8"},
  };
  if (v.kind == Value::Kind::kStr && v.s.rfind("torch.", 0) == 0) {
    const std::string_view name = std::string_view(v.s).substr(6);
    for (const auto& [from, to] : kDtypes)
      if (name == from) return Value::str(to);
  }
  return v;
}

// ---- the table ----------------------------------------------------------------

namespace {

// Constructors the generated rows use (gen_table.py).
Value NONE() { return Value::none(); }
Value B(bool v) { return Value::boolean(v); }
Value I(int64_t v) { return Value::integer(v); }
Value F(double v) { return Value::real(v); }
Value S(const char* v) { return Value::str(v); }
Value T(std::initializer_list<Value> items) {
  Value v;
  v.kind = Value::Kind::kTuple;
  v.items = items;
  return v;
}
Value D(std::initializer_list<std::pair<const char*, Value>> kv) {
  Value v;
  v.kind = Value::Kind::kDict;
  for (const auto& [k, x] : kv) {
    v.keys.emplace_back(k);
    v.items.push_back(x);
  }
  return v;
}
Value RG(std::optional<int64_t> lo, std::optional<int64_t> hi, std::optional<int64_t> multiple) {
  Value v;
  v.kind = Value::Kind::kRange;
  v.range = Range{lo, hi, multiple};
  return v;
}
Row R(const char* name, const char* op, const char* doc, std::vector<Constraint> constraints,
      Value spec) {
  return Row{name, op, doc, std::move(constraints), std::move(spec)};
}

}  // namespace

const std::vector<Row>& rows() {
  static const std::vector<Row> table = {
#include "registry_table.inc"
  };
  return table;
}

const std::vector<const Row*>& rows_of(std::string_view op) {
  static const std::unordered_map<std::string, std::vector<const Row*>> by_op = [] {
    std::unordered_map<std::string, std::vector<const Row*>> m;
    for (const Row& r : rows()) m[r.op].push_back(&r);
    return m;
  }();
  static const std::vector<const Row*> none;
  auto it = by_op.find(std::string(op));
  return it == by_op.end() ? none : it->second;
}

std::vector<std::pair<std::string, std::vector<std::string>>> ops() {
  std::vector<std::pair<std::string, std::vector<std::string>>> out;
  for (const Row& r : rows()) {
    auto it = std::find_if(out.begin(), out.end(), [&](const auto& p) { return p.first == r.op; });
    if (it == out.end()) it = out.insert(out.end(), {r.op, {}});
    if (std::find(it->second.begin(), it->second.end(), r.name) == it->second.end())
      it->second.push_back(r.name);
  }
  return out;
}

// ---- matching -------------------------------------------------------------------

namespace {

const Value* find(const Geometry& g, const std::string& key) {
  for (const auto& [k, v] : g)
    if (k == key) return &v;
  return nullptr;
}

Geometry normalized(const Geometry& g) {
  Geometry out;
  out.reserve(g.size());
  for (const auto& [k, v] : g) out.emplace_back(k, norm(v));
  return out;
}

// _ok(want, got): a Range covers, a tuple holds any of its members, else ==.
bool ok(const Value& want, const Value& got) {
  switch (want.kind) {
    case Value::Kind::kRange: return covers(want.range, got);
    case Value::Kind::kTuple:
      for (const Value& w : want.items)
        if (ok(w, got)) return true;
      return false;
    default: return equal(got, want);
  }
}

// Row::check / accepts on an already normalized geometry.
std::optional<std::string> check_norm(const Row& row, const Geometry& g) {
  for (const Constraint& c : row.constraints) {
    const Value* got = find(g, c.key);
    if (!got) return c.key + " not given";
    if (!ok(c.want, *got)) return c.key + "=" + py_str(*got) + ", needs " + c.need;
  }
  return std::nullopt;
}

bool accepts_norm(const Row& row, const Geometry& g) {
  for (const auto& [k, v] : g) {
    const Constraint* hit = nullptr;
    for (const Constraint& c : row.constraints)
      if (c.key == k) {
        hit = &c;
        break;
      }
    if (!hit || !ok(hit->want, v)) return false;
  }
  return true;
}

}  // namespace

std::optional<std::string> Row::check(const Geometry& g) const { return check_norm(*this, normalized(g)); }
bool Row::accepts(const Geometry& g) const { return accepts_norm(*this, normalized(g)); }

std::vector<Explained> explain(std::string_view op, const Geometry& g) {
  const Geometry n = normalized(g);
  std::vector<Explained> out;
  for (const Row* r : rows_of(op)) out.push_back({r, check_norm(*r, n)});
  return out;
}

std::vector<std::vector<Value>> geometries(std::string_view op, const std::vector<std::string>& keys,
                                           const Geometry& where) {
  const Geometry w = normalized(where);
  std::vector<std::vector<Value>> out;
  for (const Row* r : rows_of(op)) {
    if (!accepts_norm(*r, w)) continue;
    std::vector<Value> point;
    bool is_point = true;
    for (const std::string& key : keys) {
      const Constraint* c = nullptr;
      for (const Constraint& x : r->constraints)
        if (x.key == key) {
          c = &x;
          break;
        }
      using K = Value::Kind;
      if (!c || (c->want.kind != K::kBool && c->want.kind != K::kInt && c->want.kind != K::kStr)) {
        is_point = false;
        break;
      }
      point.push_back(norm(c->want));
    }
    if (!is_point) continue;
    // A set of tuples: Python's tuple equality (True == 1) decides duplicates.
    const bool seen = std::any_of(out.begin(), out.end(), [&](const std::vector<Value>& p) {
      return std::equal(p.begin(), p.end(), point.begin(), point.end(),
                        [](const Value& a, const Value& b) { return equal(a, b); });
    });
    if (!seen) out.push_back(std::move(point));
  }
  return out;
}

// ---- the select log -------------------------------------------------------------

namespace {

// Two geometry values are one dict key when Python would hash and compare them
// equal: True, 1 and 1.0 are one value. NaN is never equal to anything, so each
// NaN query is its own record.
std::string canon(const Value& v) {
  using K = Value::Kind;
  static std::atomic<uint64_t> nans{0};
  switch (v.kind) {
    case K::kNone: return "N";
    case K::kBool: return v.b ? "I1" : "I0";
    case K::kInt: return "I" + std::to_string(v.i);
    case K::kBigInt: return "I" + v.s;
    case K::kStr: return "S" + std::to_string(v.s.size()) + ":" + v.s;
    case K::kFloat: {
      if (std::isnan(v.f)) return "X" + std::to_string(nans.fetch_add(1));
      if (v.f == std::floor(v.f) && v.f >= -9223372036854775808.0 && v.f < 9223372036854775808.0)
        return "I" + std::to_string(static_cast<int64_t>(v.f));
      uint64_t bits;
      std::memcpy(&bits, &v.f, sizeof bits);
      return "F" + std::to_string(bits);
    }
    default: return "?";
  }
}

struct Log {
  std::mutex mu;
  std::vector<Selection> recs;
  std::unordered_map<std::string, size_t> index;
};
Log& log() {
  static Log l;
  return l;
}

}  // namespace

const Row* select(std::string_view op, const Geometry& g) {
  Geometry n = normalized(g);
  const auto& candidates = rows_of(op);
  const Row* hit = nullptr;
  for (const Row* r : candidates)
    if (!check_norm(*r, n)) {
      hit = r;
      break;
    }
  // The record's key: the op and the (key, value) pairs sorted by key.
  std::sort(n.begin(), n.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  std::string key(op);
  for (const auto& [k, v] : n) key += '\x1f' + k + '\x1e' + canon(v);
  Log& l = log();
  std::lock_guard<std::mutex> lock(l.mu);
  auto [it, fresh] = l.index.try_emplace(key, l.recs.size());
  if (fresh) {
    Selection rec{std::string(op), n, std::nullopt, std::nullopt, 0};
    if (hit) {
      rec.kernel = hit->name;
    } else {
      std::string why;
      for (const Row* r : candidates) {
        if (!why.empty()) why += "; ";
        why += *check_norm(*r, n);
      }
      rec.reason = why.empty() ? "no kernel" : why;
    }
    l.recs.push_back(std::move(rec));
  }
  ++l.recs[it->second].count;
  return hit;
}

std::vector<Selection> selections() {
  Log& l = log();
  std::lock_guard<std::mutex> lock(l.mu);
  return l.recs;
}

}  // namespace strix::registry
