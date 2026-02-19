#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "inverted_index_builder.h"

using namespace std;
namespace py = pybind11;

void bind_inverted_index_builder(py::module_ &m) {
    py::class_<IndexBuildResult>(m, "IndexBuildResult")
        .def(py::init<>())
        .def_readonly("total_time", &IndexBuildResult::total_time)
        .def_readonly("counting_time", &IndexBuildResult::counting_time)
        .def_readonly("tokenization_time", &IndexBuildResult::tokenization_time)
        .def_readonly("bm25_time", &IndexBuildResult::bm25_time)
        .def_readonly("bm25_collection_time", &IndexBuildResult::bm25_collection_time)
        .def_readonly("tokenize_time", &IndexBuildResult::tokenize_time)
        .def_readonly("register_time", &IndexBuildResult::register_time)
        .def_readonly("add_tokens_time", &IndexBuildResult::add_tokens_time)
        .def_readonly("memory_estimation_time", &IndexBuildResult::memory_estimation_time)
        .def_readonly("persist_time", &IndexBuildResult::persist_time)
        .def_readonly("merge_time", &IndexBuildResult::merge_time)
        .def_readonly("num_documents", &IndexBuildResult::num_documents)
        .def_readonly("tier_doc_counts", &IndexBuildResult::tier_doc_counts)
        .def_readonly("index_path", &IndexBuildResult::index_path)
        .def("__repr__", [](const IndexBuildResult &r) {
            string repr = "<IndexBuildResult total_time=" + to_string(r.total_time) +
                          "s documents=" + to_string(r.num_documents) +
                          " tiers=" + to_string(r.tier_doc_counts.size()) +
                          " index_path=" + r.index_path;
            for (size_t i = 0; i < r.tier_doc_counts.size(); i++) {
                repr +=
                    " tier" + to_string(i + 1) + "=" + to_string(r.tier_doc_counts[i]);
            }
            repr += ">";
            return repr;
        });

    m.def(
        "build_tiered_index",
        &build_tiered_index,
        py::arg("filename"),
        py::arg("index_dir"),
        py::arg("percentiles") = vector<double>(),
        py::arg("max_memory_mb") = 500,
        py::arg("verbose") = false
    );
}
