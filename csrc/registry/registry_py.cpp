// SPDX-License-Identifier: GPL-3.0-only
// The registry's Python API (strix.select, explain, geometries, kernels, ops,
// selections and the Range class), on top of registry.h. python/strix/__init__.py
// re-exports these from _C.
//
// Geometry values are None, bool, int, float, str or torch.dtype (taken as
// its str(), "torch.bfloat16"); anything else is a TypeError.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "dispatch/pymodule.h"
#include "registry/registry.h"

namespace py = pybind11;
namespace reg = strix::registry;

namespace {

using Kind = reg::Value::Kind;

reg::Value to_value(py::handle h, const std::string& key) {
  PyObject* o = h.ptr();
  if (o == Py_None) return reg::Value::none();
  if (PyBool_Check(o)) return reg::Value::boolean(o == Py_True);
  if (PyLong_Check(o)) {
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(o, &overflow);
    if (v == -1 && PyErr_Occurred()) throw py::error_already_set();
    if (overflow == 0) return reg::Value::integer(v);
    return reg::Value::big(py::str(h).cast<std::string>());
  }
  if (PyFloat_Check(o)) return reg::Value::real(PyFloat_AS_DOUBLE(o));
  if (PyUnicode_Check(o)) return reg::Value::str(h.cast<std::string>());
  if (std::strcmp(Py_TYPE(o)->tp_name, "torch.dtype") == 0)
    return reg::Value::str(py::str(h).cast<std::string>());
  throw py::type_error("strix registry: geometry value " + key + " is a " +
                       Py_TYPE(o)->tp_name + "; expected None, bool, int, float, str or torch.dtype");
}

reg::Geometry to_geometry(const py::kwargs& kw) {
  reg::Geometry g;
  g.reserve(kw.size());
  for (auto item : kw) {
    std::string key = py::str(item.first).cast<std::string>();
    reg::Value v = to_value(item.second, key);
    g.emplace_back(std::move(key), std::move(v));
  }
  return g;
}

py::object from_value(const reg::Value& v) {
  switch (v.kind) {
    case Kind::kNone: return py::none();
    case Kind::kBool: return py::bool_(v.b);
    case Kind::kInt: return py::int_(v.i);
    case Kind::kBigInt: return py::reinterpret_steal<py::object>(PyLong_FromString(v.s.c_str(), nullptr, 10));
    case Kind::kFloat: return py::float_(v.f);
    case Kind::kStr: return py::str(v.s);
    case Kind::kRange: return py::cast(v.range);
    case Kind::kTuple: {
      py::tuple t(v.items.size());
      for (size_t i = 0; i < v.items.size(); ++i) t[i] = from_value(v.items[i]);
      return std::move(t);
    }
    case Kind::kDict: {
      py::dict d;
      for (size_t i = 0; i < v.items.size(); ++i) d[py::str(v.keys[i])] = from_value(v.items[i]);
      return std::move(d);
    }
  }
  return py::none();
}

py::object opt_str(const std::optional<std::string>& s) {
  return s ? py::object(py::str(*s)) : py::none();
}

py::object opt_int(const std::optional<int64_t>& v) {
  return v ? py::object(py::int_(*v)) : py::none();
}

void add_registry(py::module_& m) {
  py::register_exception_translator([](std::exception_ptr p) {
    try {
      if (p) std::rethrow_exception(p);
    } catch (const reg::ZeroDivision& e) {
      PyErr_SetString(PyExc_ZeroDivisionError, e.what());
    }
  });

  // Range: frozen, hashable; the dataclass it replaces had the same fields.
  py::class_<reg::Range>(m, "Range", py::is_final(),
                         "Numeric bound on a geometry value: Range(lo=6) means 6 or more; "
                         "Range(lo=128, multiple=128) means 128, 256, 384, ...")
      .def(py::init([](std::optional<int64_t> lo, std::optional<int64_t> hi,
                       std::optional<int64_t> multiple) { return reg::Range{lo, hi, multiple}; }),
           py::arg("lo") = py::none(), py::arg("hi") = py::none(), py::arg("multiple") = py::none())
      .def_property_readonly("lo", [](const reg::Range& r) { return opt_int(r.lo); })
      .def_property_readonly("hi", [](const reg::Range& r) { return opt_int(r.hi); })
      .def_property_readonly("multiple", [](const reg::Range& r) { return opt_int(r.multiple); })
      .def("covers",
           [](const reg::Range& r, py::handle got) {
             // Anything but an int (a bool is not one) is outside every bound.
             if (!PyLong_Check(got.ptr()) || PyBool_Check(got.ptr())) return false;
             return reg::covers(r, to_value(got, "got"));
           },
           py::arg("got"))
      .def("__str__", [](const reg::Range& r) { return reg::to_string(r); })
      .def("__repr__",
           [](const reg::Range& r) {
             auto f = [](const std::optional<int64_t>& v) {
               return v ? std::to_string(*v) : std::string("None");
             };
             return "Range(lo=" + f(r.lo) + ", hi=" + f(r.hi) + ", multiple=" + f(r.multiple) + ")";
           })
      .def("__eq__",
           [](const reg::Range& a, py::handle b) -> py::object {
             if (!py::isinstance<reg::Range>(b)) return py::reinterpret_borrow<py::object>(Py_NotImplemented);
             return py::bool_(a == b.cast<const reg::Range&>());
           })
      .def("__hash__",
           [](const reg::Range& r) {
             return py::hash(py::make_tuple(opt_int(r.lo), opt_int(r.hi), opt_int(r.multiple)));
           })
      .def(py::pickle(
          [](const reg::Range& r) { return py::make_tuple(opt_int(r.lo), opt_int(r.hi), opt_int(r.multiple)); },
          [](py::tuple t) {
            return reg::Range{t[0].cast<std::optional<int64_t>>(), t[1].cast<std::optional<int64_t>>(),
                              t[2].cast<std::optional<int64_t>>()};
          }));
  m.attr("Range").attr("__match_args__") = py::make_tuple("lo", "hi", "multiple");

  m.def("select",
        [](const std::string& op, const py::kwargs& geometry) -> py::object {
          const reg::Row* row = reg::select(op, to_geometry(geometry));
          return row ? py::object(py::str(row->name)) : py::none();
        },
        py::arg("op"),
        "select(op, **geometry): name of the first kernel of `op` that takes the geometry, "
        "or None; the query is recorded (selections()).");

  m.def("explain",
        [](const std::string& op, const py::kwargs& geometry) {
          py::list out;
          for (const reg::Explained& e : reg::explain(op, to_geometry(geometry))) {
            py::dict d;
            d["name"] = e.row->name;
            d["ok"] = !e.reason.has_value();
            d["reason"] = opt_str(e.reason);
            out.append(std::move(d));
          }
          return out;
        },
        py::arg("op"),
        "explain(op, **geometry): one {name, ok, reason} per kernel row of `op`, in priority order.");

  m.def("geometries",
        [](const std::string& op, const py::args& keys, const py::kwargs& where) {
          std::vector<std::string> ks;
          for (auto k : keys) ks.push_back(k.cast<std::string>());
          py::set out;
          for (const auto& point : reg::geometries(op, ks, to_geometry(where))) {
            py::tuple t(point.size());
            for (size_t i = 0; i < point.size(); ++i) t[i] = from_value(point[i]);
            out.add(std::move(t));
          }
          return out;
        },
        py::arg("op"),
        "geometries(op, *keys, **where): the shape points `op` covers, as tuples of `keys`, "
        "rows narrowed by `where` first.");

  m.def("kernels",
        []() {
          py::list out;
          for (const reg::Row& r : reg::rows()) {
            py::dict cons;
            for (const reg::Constraint& c : r.constraints) cons[py::str(c.key)] = from_value(c.want);
            py::dict d;
            d["name"] = r.name;
            d["op"] = r.op;
            d["doc"] = r.doc;
            d["constraints"] = std::move(cons);
            d["spec"] = from_value(r.spec);
            out.append(std::move(d));
          }
          return out;
        },
        "kernels(): every table row as a dict (name, op, doc, constraints, spec).");

  m.def("ops",
        []() {
          py::dict out;
          for (const auto& [op, names] : reg::ops()) {
            py::list l;
            for (const std::string& n : names) l.append(n);
            out[py::str(op)] = std::move(l);
          }
          return out;
        },
        "ops(): op -> names of the kernels implementing it, in priority order.");

  m.def("selections",
        []() {
          py::list out;
          for (const reg::Selection& s : reg::selections()) {
            py::dict query;
            for (const auto& [k, v] : s.query) query[py::str(k)] = from_value(v);
            py::dict d;
            d["op"] = s.op;
            d["query"] = std::move(query);
            d["kernel"] = opt_str(s.kernel);
            d["reason"] = opt_str(s.reason);
            d["count"] = s.count;
            out.append(std::move(d));
          }
          return out;
        },
        "selections(): one record per distinct select() query (op, query, kernel, reason, count).");
}

}  // namespace

STRIX_PY_REGISTER(add_registry);
