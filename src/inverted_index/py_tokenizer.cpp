#include "tokenizer.cpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(se_tokenizer, m) {
    m.doc() = "Python bindings for SETokenizer";

    py::class_<StemmedToken>(m, "StemmedToken")
        .def_readonly("stemmed", &StemmedToken::stemmed)
        .def_readonly("start", &StemmedToken::start)
        .def_readonly("end", &StemmedToken::end);

    py::class_<SETokenizer>(m, "SETokenizer")
        .def(py::init<>())
        .def("tokenize", &SETokenizer::tokenize);
}
