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

    py::class_<TextFeatureResults>(m, "TextFeatureResults")
        .def_readonly("bm25_url", &TextFeatureResults::bm25_url)
        .def_readonly("bm25_title", &TextFeatureResults::bm25_title)
        .def_readonly("bm25_body", &TextFeatureResults::bm25_body)
        .def_readonly("num_matched_terms", &TextFeatureResults::num_matched_terms)
        .def_readonly("frac_matched_terms", &TextFeatureResults::frac_matched_terms)
        .def_readonly(
            "first_occurrence_title", &TextFeatureResults::first_occurrence_title
        )
        .def_readonly("first_occurrence_body", &TextFeatureResults::first_occurrence_body)
        .def_readonly("exact_phrase_match", &TextFeatureResults::exact_phrase_match)
        .def_readonly("bigram_coverage", &TextFeatureResults::bigram_coverage)
        .def_readonly("tfidf_cosine", &TextFeatureResults::tfidf_cosine)
        .def_readonly("url_depth", &TextFeatureResults::url_depth)
        .def_readonly("len_title", &TextFeatureResults::len_title)
        .def_readonly("len_body", &TextFeatureResults::len_body);

    m.def(
        "compute_text_features",
        [](const vector<string> &tokenized_query,
           py::list docs,
           const vector<vector<string>> &tokenized_urls,
           double k1,
           double b) {
            vector<const Document *> ptrs;
            ptrs.reserve(docs.size());
            for (auto item : docs)
                ptrs.push_back(&item.cast<Document &>());
            return compute_text_features(tokenized_query, ptrs, tokenized_urls, k1, b);
        },
        py::arg("tokenized_query"),
        py::arg("docs"),
        py::arg("tokenized_urls"),
        py::arg("k1") = 1.5,
        py::arg("b") = 0.75,
        "Compute all text features in a single batched call"
    );

    m.def(
        "compute_text_features_by_idx",
        &compute_text_features_by_idx,
        py::arg("index"),
        py::arg("doc_idxs"),
        py::arg("raw_query"),
        py::arg("k1") = 1.5,
        py::arg("b") = 0.75,
        "Compute all text features by document indices without crossing the pybind11 boundary"
    );
}
