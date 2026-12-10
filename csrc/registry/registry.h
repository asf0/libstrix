// SPDX-License-Identifier: GPL-3.0-only
// The kernel registry in C++: the table csrc/registry/gen_table.py generates
// from csrc/registry/kernels.py, and the matcher that answers "which kernel
// takes this geometry". The Python API (strix.select, explain, geometries,
// kernels, ops, selections, Range) is registry_py.cpp on top of this; C++
// callers (the dispatch layer) use the functions below directly.
//
// It reproduces what python/strix/registry.py did, rule for rule (the frozen
// copy is tests/legacy/registry.py; tests/test_registry_cpp.py compares them):
//
//   - a geometry value is None, bool, int, float or str; `got == want`
//     follows Python, so True == 1 == 1.0 and None only equals None
//   - a torch.dtype (or the string "torch.bfloat16") is spelled as the table
//     does, "bf16" (norm)
//   - the first row of an op whose constraints all hold wins
//   - select() records each distinct (op, geometry) once, with a count
#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::registry {

// Numeric bound on a geometry value: Range{.lo = 6} is 6 or more;
// Range{.lo = 128, .multiple = 128} is 128, 256, 384, ...
struct Range {
  std::optional<int64_t> lo, hi, multiple;
  bool operator==(const Range& o) const {
    return lo == o.lo && hi == o.hi && multiple == o.multiple;
  }
};

// A value of the table (constraint, spec) or of a query geometry.
struct Value {
  enum class Kind : uint8_t { kNone, kBool, kInt, kBigInt, kFloat, kStr, kRange, kTuple, kDict };
  Kind kind = Kind::kNone;
  bool b = false;
  int64_t i = 0;
  double f = 0;
  std::string s;  // kStr; kBigInt: the decimal digits of an int outside int64
  Range range;    // kRange
  std::vector<Value> items;        // kTuple; kDict values
  std::vector<std::string> keys;   // kDict keys, in order

  static Value none() { return {}; }
  static Value boolean(bool v) { Value x; x.kind = Kind::kBool; x.b = v; return x; }
  static Value integer(int64_t v) { Value x; x.kind = Kind::kInt; x.i = v; return x; }
  static Value big(std::string digits) { Value x; x.kind = Kind::kBigInt; x.s = std::move(digits); return x; }
  static Value real(double v) { Value x; x.kind = Kind::kFloat; x.f = v; return x; }
  static Value str(std::string v) { Value x; x.kind = Kind::kStr; x.s = std::move(v); return x; }
};

// Geometry of a query: key -> value, in the order the caller gave them.
using Geometry = std::vector<std::pair<std::string, Value>>;

// Python's int % 0.
struct ZeroDivision : std::runtime_error {
  ZeroDivision() : std::runtime_error("integer modulo by zero") {}
};

// Range.covers(got): an int (not a bool) inside the bound.
bool covers(const Range& r, const Value& got);
// Range.__str__: "in 1..8", ">= 6", "<= 8", "any", plus ", multiple of m".
std::string to_string(const Range& r);
// `a == b` as Python evaluates it for the value kinds above.
bool equal(const Value& a, const Value& b);
// str(v) as Python prints it (floats as repr, bools as True / False).
std::string py_str(const Value& v);
// The table's spelling of a dtype: "torch.bfloat16" -> "bf16"; else unchanged.
Value norm(Value v);

struct Constraint {
  std::string key;
  Value want;        // a value, a kTuple of allowed values (or Ranges), or a kRange
  std::string need;  // "== 128", "in ('bf16', 'fp32')", ">= 6": the reason text
};

struct Row {
  std::string name, op, doc;
  std::vector<Constraint> constraints;  // order is the order failures are reported in
  Value spec;                           // kDict, informational
  // nullopt when the geometry satisfies every constraint, else why not.
  std::optional<std::string> check(const Geometry& g) const;
  // Whether the (partial) geometry falls inside this row.
  bool accepts(const Geometry& g) const;
};

// Every row, in table order.
const std::vector<Row>& rows();
// Rows of one op, in priority order (empty for an unknown op).
const std::vector<const Row*>& rows_of(std::string_view op);
// op -> kernel names, ops in order of first appearance.
std::vector<std::pair<std::string, std::vector<std::string>>> ops();

struct Explained {
  const Row* row;
  std::optional<std::string> reason;  // nullopt: the row takes the geometry
};
std::vector<Explained> explain(std::string_view op, const Geometry& g);

// First row of `op` that takes `g`, or nullptr. Records the query.
const Row* select(std::string_view op, const Geometry& g);

// The shape points `op` covers as tuples of `keys`, rows narrowed by `where`
// first; rows whose value for a key is not a single bool / int / str skip.
std::vector<std::vector<Value>> geometries(std::string_view op,
                                           const std::vector<std::string>& keys,
                                           const Geometry& where);

struct Selection {
  std::string op;
  Geometry query;  // sorted by key, values normalized, as first seen
  std::optional<std::string> kernel;
  std::optional<std::string> reason;  // why nothing took it (nullopt if something did)
  int64_t count;
};
// Snapshot of the select() log, in first-seen order.
std::vector<Selection> selections();

}  // namespace strix::registry
