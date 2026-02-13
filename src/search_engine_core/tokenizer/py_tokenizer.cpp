#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "tokenizer.h"

namespace py = pybind11;

void bind_tokenizer(py::module_ &m) {
    py::class_<StemmedToken>(m, "StemmedToken")
        .def(py::init<>())
        .def_readwrite("stemmed", &StemmedToken::stemmed)
        .def_readwrite("start", &StemmedToken::start)
        .def_readwrite("end", &StemmedToken::end)
        .def("__repr__", [](const StemmedToken &t) {
            return "<StemmedToken stemmed='" + t.stemmed +
                   "' start=" + std::to_string(t.start) +
                   " end=" + std::to_string(t.end) + ">";
        });

    py::class_<Tokenizer>(m, "Tokenizer")
        .def(py::init<>())
        .def("tokenize", &Tokenizer::tokenize);
}
