#include <pybind11/pybind11.h>

namespace py = pybind11;

void bind_tokenizer(py::module_ &);
void bind_snippeter(py::module_ &);
void bind_inverted_index(py::module_ &);
void bind_inverted_index_builder(py::module_ &);
void bind_text_features(py::module_ &);

PYBIND11_MODULE(search_engine_core, m) {
    bind_tokenizer(m);
    bind_snippeter(m);
    bind_inverted_index(m);
    bind_inverted_index_builder(m);
    bind_text_features(m);
}
