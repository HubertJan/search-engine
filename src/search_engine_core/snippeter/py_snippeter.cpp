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
            "get_highlighted_title",
            &Snippeter::get_highlighted_title,
            py::arg("doc"),
            "Return the document title with query matches highlighted"
        )
        .def(
            "get_highlighted_snippet",
            &Snippeter::get_highlighted_snippet,
            py::arg("doc"),
            "Return the best snippet from the document body with query matches "
            "highlighted"
        )
        .def("__repr__", [](const Snippeter &s) { return "<Snippeter>"; });
}
