from dataclasses import dataclass
import mmap
import os
import struct
from typing import Self


@dataclass
class Document:
    id: str
    url: str
    title: str
    body: str
    title_stems: list[str]
    body_stems: list[str]
    title_tokens: dict[str, list[str]]
    body_tokens: dict[str, list[str]]


class InvertedIndex:
    def __init__(self):
        self.tokens: dict[str, tuple[int, int]] = {}
        self.documents: list[Document] = []
        self.title_postings_cache: dict[int, list[int]] = {}
        self.body_postings_cache: dict[int, list[int]] = {}

        self.mm_postings = None
        self.mm_docs_idx = None
        self.mm_docs = None

        self._num_documents = 0


    @property
    def num_documents(self) -> int:
        return self._num_documents


    @classmethod
    def from_directory(cls, index_directory: str) -> Self:
        inverted_index = cls()
        inverted_index.load_from_directory(index_directory)
        return inverted_index


    def load_from_directory(self, index_directory: str):
        print(os.path.join(index_directory, "tokens.idx"))
        f_tokens = open(os.path.join(index_directory, "tokens.idx"), "rb")
        mm_tokens = mmap.mmap(f_tokens.fileno(), 0, access=mmap.ACCESS_READ)
        f_postings = open(os.path.join(index_directory, "postings.bin"), "rb")
        self.mm_postings = mmap.mmap(f_postings.fileno(), 0, access=mmap.ACCESS_READ)

        buf = mm_tokens
        size = len(buf)
        off = 0

        if off + 4 > size:
            raise ValueError("tokens.idx too small: missing dictionary size")

        (N,) = struct.unpack_from("<I", buf, off)
        off += 4

        self.tokens = {}

        for _ in range(N):
            if off + 2 > size:
                raise ValueError("tokens.idx truncated before token length")
            (tlen,) = struct.unpack_from("<H", buf, off)
            off += 2

            if off + tlen > size:
                raise ValueError("tokens.idx truncated in token string")
            token = buf[off:off + tlen].decode()
            off += tlen

            if off + 16 > size:
                raise ValueError("tokens.idx truncated in postings metadata")
            postings_offset, postings_len = struct.unpack_from("<QQ", buf, off)
            off += 16

            self.tokens[token] = (postings_offset, postings_len)

        f_docs_idx = open(os.path.join(index_directory, "documents.idx"), "rb")
        self.mm_docs_idx = mmap.mmap(f_docs_idx.fileno(), 0, access=mmap.ACCESS_READ)
        buf_idx = self.mm_docs_idx
        size_idx = len(buf_idx)
        if size_idx < 4:
            raise ValueError("documents.idx too small")

        (docN,) = struct.unpack_from("<I", buf_idx, 0)
        self._num_documents = docN

        expected_min = 4 + docN * (8 + 8)
        if size_idx < expected_min:
            raise ValueError("documents.idx truncated")

        f_docs = open(os.path.join(index_directory, "documents.bin"), "rb")
        self.mm_docs = mmap.mmap(f_docs.fileno(), 0, access=mmap.ACCESS_READ)


    def get_postings(self, token: str):
        if token not in self.tokens:
            return {"title": {}, "body": {}}

        offset, length = self.tokens[token]
        buf = self.mm_postings

        end = offset + length
        pos = offset

        def read_int32():
            nonlocal pos
            val = struct.unpack_from("<i", buf, pos)[0]
            pos += 4
            return val

        def read_positions():
            nonlocal pos
            count = read_int32()
            if count == 0:
                return []
            positions = list(struct.unpack_from(f"<{count}i", buf, pos))
            pos += count * 4
            return positions

        def read_posting_list():
            nonlocal pos
            out = {}
            entry_count = read_int32()
            for _ in range(entry_count):
                docid = read_int32()
                positions = read_positions()
                out[docid] = positions
            return out

        title = read_posting_list()
        body = read_posting_list()

        return title, body


    def get_document(self, doc_idx: int) -> Document:
        if doc_idx < 0 or doc_idx >= self.num_documents:
            raise IndexError("doc_idx out of range")

        entry_offset = 4 + doc_idx * 16
        off, length = struct.unpack_from("<QQ", self.mm_docs_idx, entry_offset)

        buf = memoryview(self.mm_docs)[off : off + length]
        pos = 0

        def read_string():
            nonlocal pos
            if pos + 4 > len(buf):
                raise ValueError("documents.bin truncated before string length")
            (length_s,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            if length_s:
                if pos + length_s > len(buf):
                    raise ValueError("documents.bin truncated in string data")
                s = buf[pos:pos + length_s].tobytes().decode("utf-8")
                pos += length_s
                return s
            else:
                return ""


        def read_token_pair_dict() -> dict[str, list[str]]:
            nonlocal pos
            if pos + 4 > len(buf):
                raise ValueError("documents.bin truncated before vector length")
            (count,) = struct.unpack_from("<I", buf, pos)
            pos += 4

            result_dict: dict[str, list[str]] = {}
            stemmed_tokens: list[str] = []

            for _ in range(count):
                if pos + 4 > len(buf):
                    raise ValueError("documents.bin truncated before orig length")
                (len_orig,) = struct.unpack_from("<I", buf, pos)
                pos += 4
                if pos + len_orig > len(buf):
                    raise ValueError("documents.bin truncated in orig bytes")

                orig = buf[pos:pos + len_orig].tobytes().decode("utf-8", errors="replace") if len_orig else ""
                pos += len_orig

                if pos + 4 > len(buf):
                    raise ValueError("documents.bin truncated before stem length")
                (len_stem,) = struct.unpack_from("<I", buf, pos)
                pos += 4
                if pos + len_stem > len(buf):
                    raise ValueError("documents.bin truncated in stem bytes")

                stem = buf[pos:pos + len_stem].tobytes().decode("utf-8") if len_stem else ""
                pos += len_stem

                result_dict.setdefault(stem, []).append(orig)
                stemmed_tokens.append(stem)

            return stemmed_tokens, result_dict

        doc_id = read_string()
        url = read_string()
        title = read_string()
        body = read_string()

        title_stems, title_tokens = read_token_pair_dict()
        body_stems, body_tokens = read_token_pair_dict()

        return Document(
            id=doc_id,
            url=url,
            title=title,
            body=body,
            title_stems=title_stems,
            body_stems=body_stems,
            title_tokens=title_tokens,
            body_tokens=body_tokens
        )
