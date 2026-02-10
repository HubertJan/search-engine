#include "inverted_index.cpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

namespace py = pybind11;

PYBIND11_MODULE(se_inverted_index, m) {
    m.doc() = "Python bindings for InvertedIndex";

    // Note: StemmedToken is bound in se_tokenizer module and imported there

    // Bind PostingLists struct
    py::class_<PostingLists>(m, "PostingLists")
        .def(py::init<>())
        .def_readwrite("title", &PostingLists::title)
        .def_readwrite("body", &PostingLists::body)
        .def("__repr__", [](const PostingLists &pl) {
            return "<PostingLists title_docs=" +
                   std::to_string(pl.title.size()) +
                   " body_docs=" + std::to_string(pl.body.size()) + ">";
        });

    // Bind DocumentTokens struct
    py::class_<DocumentTokens>(m, "DocumentTokens")
        .def(py::init<>())
        .def_readwrite("title_tokens", &DocumentTokens::title_tokens)
        .def_readwrite("body_tokens", &DocumentTokens::body_tokens)
        .def("__repr__", [](const DocumentTokens &dt) {
            return "<DocumentTokens title_tokens=" +
                   std::to_string(dt.title_tokens.size()) +
                   " body_tokens=" + std::to_string(dt.body_tokens.size()) +
                   ">";
        });

    // Bind Document struct
    py::class_<Document>(m, "Document")
        .def(
            py::init<
                const std::string &,
                const std::string &,
                const std::string &,
                const std::string &>(),
            py::arg("id"),
            py::arg("url"),
            py::arg("title"),
            py::arg("body")
        )
        .def_readwrite("id", &Document::id)
        .def_readwrite("url", &Document::url)
        .def_readwrite("title", &Document::title)
        .def_readwrite("body", &Document::body)
        .def("__repr__", [](const Document &d) {
            return "<Document id='" + d.id + "' url='" + d.url + "' title='" +
                   d.title.substr(0, 50) + "...'>";
        });

    // Bind InvertedIndex class
    py::class_<InvertedIndex>(m, "InvertedIndex")
        .def(
            py::init<const std::string &>(),
            py::arg("index_dir"),
            "Initialize InvertedIndex from the given index directory"
        )
        .def(
            "document_count",
            &InvertedIndex::document_count,
            "Get the total number of documents in the index"
        )
        .def(
            "get_postings",
            &InvertedIndex::get_postings,
            py::arg("token"),
            "Get posting lists for a given token. Returns None if token not "
            "found."
        )
        .def(
            "get_document_tokens",
            &InvertedIndex::get_document_tokens,
            py::arg("docid"),
            "Get tokens for a document by ID. Returns None if docid is invalid."
        )
        .def(
            "get_document",
            &InvertedIndex::get_document,
            py::arg("docid"),
            "Get document by ID. Returns None if docid is invalid."
        )
        .def("__repr__", [](const InvertedIndex &idx) {
            return "<InvertedIndex documents=" +
                   std::to_string(idx.document_count()) + ">";
        });
}
