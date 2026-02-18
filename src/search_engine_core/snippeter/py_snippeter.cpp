#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "snippeter.h"

using namespace std;
namespace py = pybind11;

void bind_snippeter(py::module_ &m) {
    py::class_<Snippeter>(m, "Snippeter")
        .def(
            py::init<vector<string>, size_t, string, string>(),
            py::arg("queries"),
            py::arg("window_size") = 250,
            py::arg("highlight_start") = "[bold yellow]",
            py::arg("highlight_end") = "[/bold yellow]"
        )
        .def(
            "get_highlighted_snippet",
            &Snippeter::get_highlighted_snippet,
            py::arg("input"),
            py::arg("input_tokens"),
            "Return the best snippet from the given input with query matches highlighted"
        )
        .def("__repr__", [](const Snippeter &s) { return "<Snippeter>"; });
}
