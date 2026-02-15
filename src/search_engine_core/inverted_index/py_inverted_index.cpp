#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "inverted_index.h"

using namespace std;
namespace py = pybind11;

void bind_inverted_index(py::module_ &m) {
    py::class_<PostingLists>(m, "PostingLists")
        .def(py::init<>())
        .def_readwrite("title", &PostingLists::title)
        .def_readwrite("body", &PostingLists::body)
        .def("__repr__", [](const PostingLists &pl) {
            return "<PostingLists title_docs=" + to_string(pl.title.size()) +
                   " body_docs=" + to_string(pl.body.size()) + ">";
        });

    py::class_<DocumentTokens>(m, "DocumentTokens")
        .def(py::init<>())
        .def_readwrite("title_tokens", &DocumentTokens::title_tokens)
        .def_readwrite("body_tokens", &DocumentTokens::body_tokens)
        .def("__repr__", [](const DocumentTokens &dt) {
            return "<DocumentTokens title_tokens=" + to_string(dt.title_tokens.size()) +
                   " body_tokens=" + to_string(dt.body_tokens.size()) + ">";
        });

    py::class_<Document>(m, "Document")
        .def(
            py::init<
                const string &,
                const string &,
                const string &,
                const string &,
                const vector<StemmedToken> &,
                const vector<StemmedToken> &>(),
            py::arg("id"),
            py::arg("url"),
            py::arg("title"),
            py::arg("body"),
            py::arg("title_tokens"),
            py::arg("body_tokens")
        )
        .def_readwrite("id", &Document::id)
        .def_readwrite("url", &Document::url)
        .def_readwrite("title", &Document::title)
        .def_readwrite("body", &Document::body)
        .def_readwrite("title_tokens", &Document::title_tokens)
        .def_readwrite("body_tokens", &Document::body_tokens)
        .def("__repr__", [](const Document &d) {
            return "<Document id='" + d.id + "' url='" + d.url + "' title='" +
                   d.title.substr(0, 50) + "...'>";
        });

    py::class_<InvertedIndex>(m, "InvertedIndex")
        .def(py::init<const string &>(), py::arg("index_dir"))
        .def("document_count", &InvertedIndex::document_count)
        .def("get_postings", &InvertedIndex::get_postings, py::arg("token"))
        .def("get_document_tokens", &InvertedIndex::get_document_tokens, py::arg("docid"))
        .def("get_document", &InvertedIndex::get_document, py::arg("docid"))
        .def("__repr__", [](const InvertedIndex &idx) {
            return "<InvertedIndex documents=" + to_string(idx.document_count()) + ">";
        });
}
