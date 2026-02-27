#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "text_features.h"

using namespace std;
namespace py = pybind11;

void bind_text_features(py::module_ &m) {
    m.def(
        "get_bm25_scores",
        &get_bm25_scores,
        py::arg("tokenized_query"),
        py::arg("tokenized_texts"),
        py::arg("k1") = 1.5,
        py::arg("b") = 0.75,
        "Return the bm25 score for every document given a query"
    );

    m.def(
        "get_num_matched_terms",
        &get_num_matched_terms,
        py::arg("tokenized_query"),
        py::arg("tokenized_texts"),
        "Return the number of query terms matched in each text"
    );

    m.def(
        "get_frac_matched_terms",
        &get_frac_matched_terms,
        py::arg("tokenized_query"),
        py::arg("tokenized_texts"),
        "Return the fraction of query terms matched in each text"
    );

    m.def(
        "get_first_occurrence",
        &get_first_occurrence,
        py::arg("tokenized_query"),
        py::arg("tokenized_texts"),
        "Return the normalized position of the first occurrence of any query term in "
        "each text"
    );

    m.def(
        "get_exact_phrase_match",
        &get_exact_phrase_match,
        py::arg("tokenized_query"),
        py::arg("tokenized_texts"),
        "Return 1 if the exact query phrase appears in the text, otherwise 0"
    );

    m.def(
        "get_bigram_coverage",
        &get_bigram_coverage,
        py::arg("tokenized_query"),
        py::arg("tokenized_texts"),
        "Return the number of query bigrams matched in each text"
    );
}
