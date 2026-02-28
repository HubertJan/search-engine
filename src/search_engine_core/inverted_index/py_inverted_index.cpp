#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

#include "inverted_index.h"

PYBIND11_MAKE_OPAQUE(std::unordered_map<int, std::vector<int>>);

using namespace std;
namespace py = pybind11;

void bind_inverted_index(py::module_ &m) {
    py::bind_map<unordered_map<int, vector<int>>>(m, "PostingMap");

    py::class_<PostingLists>(m, "PostingLists")
        .def(py::init<>())
        .def_readwrite("title", &PostingLists::title)
        .def_readwrite("body", &PostingLists::body)
        .def("__repr__", [](const PostingLists &pl) {
            return "<PostingLists title_docs=" + to_string(pl.title.size()) +
                   " body_docs=" + to_string(pl.body.size()) + ">";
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
        .def_property_readonly(
            "title_token_count", [](const Document &d) { return d.title_tokens.size(); }
        )
        .def_property_readonly(
            "body_token_count", [](const Document &d) { return d.body_tokens.size(); }
        )
        .def_property_readonly("title_stems", [](const Document &d) {
            vector<string> stems;
            stems.reserve(d.title_tokens.size());
            for (const auto &t : d.title_tokens)
                stems.push_back(t.stemmed);
            return stems;
        })
        .def_property_readonly("body_stems", [](const Document &d) {
            vector<string> stems;
            stems.reserve(d.body_tokens.size());
            for (const auto &t : d.body_tokens)
                stems.push_back(t.stemmed);
            return stems;
        })
        .def("__repr__", [](const Document &d) {
            return "<Document id='" + d.id + "' url='" + d.url + "' title='" +
                   d.title.substr(0, 50) + "...'>";
        });

    py::class_<InvertedIndex>(m, "InvertedIndex")
        .def(py::init<const string &>(), py::arg("index_dir"))
        .def_property_readonly("num_tiers", &InvertedIndex::num_tiers)
        .def_property_readonly("num_documents", &InvertedIndex::num_documents)
        .def_property_readonly("vocab_size", &InvertedIndex::vocab_size)
        .def("get_vocab_size", &InvertedIndex::get_vocab_size, py::arg("tier"))
        .def("contains", &InvertedIndex::contains, py::arg("token"), py::arg("tier"))
        .def(
            "get_postings",
            &InvertedIndex::get_postings,
            py::arg("token"),
            py::arg("tier")
        )
        .def("get_document", &InvertedIndex::get_document, py::arg("docid"))
        .def("__repr__", [](const InvertedIndex &idx) {
            return "<InvertedIndex documents=" + to_string(idx.num_documents()) + ">";
        });
}
