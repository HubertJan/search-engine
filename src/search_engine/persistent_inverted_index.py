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
    title_tokens: list[tuple[str, int, int]]
    body_tokens: list[tuple[str, int, int]]


class InvertedIndex:
    def __init__(self):
        self.tokens: dict[str, tuple[int, int]] = {}

        self.mm_postings = None
        self.mm_docs_idx = None
        self.mm_docs = None


        self._num_documents = 0


    @property
    def num_documents(self) -> int:
        return self._num_documents



    @property
    def num_documents(self) -> int:
        return self._num_documents


    @classmethod
    def from_directory(cls, index_directory: str) -> Self:
        inverted_index = cls()
        inverted_index.load_from_directory(index_directory)
        return inverted_index


    def load_from_directory(self, index_directory: str):
        f_tokens = open(os.path.join(index_directory, "tokens.idx"), "rb")
        mm_tokens = mmap.mmap(f_tokens.fileno(), 0, access=mmap.ACCESS_READ)
        f_postings = open(os.path.join(index_directory, "postings.bin"), "rb")
        self.mm_postings = mmap.mmap(f_postings.fileno(), 0, access=mmap.ACCESS_READ)

        buf = mm_tokens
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
        f_docs = open(os.path.join(index_directory, "documents.bin"), "rb")
        self.mm_docs = mmap.mmap(f_docs.fileno(), 0, access=mmap.ACCESS_READ)


    def get_postings(self, token: str):
        if token not in self.tokens:
            return {"title": {}, "body": {}}

        offset, _ = self.tokens[token]
        buf = self.mm_postings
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
        if doc_idx < 0 or doc_idx >= self.num_documents:
            raise IndexError("doc_idx out of range")

        entry_offset = 4 + doc_idx * 16
        off, length = struct.unpack_from("<QQ", self.mm_docs_idx, entry_offset)

        buf = memoryview(self.mm_docs)[off:off+length]
        pos = 0

        def read_string() -> str:
            nonlocal pos
            if pos + 4 > len(buf):
                raise ValueError("documents.bin truncated before string length")
            (length_s,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            if length_s:
                if pos + length_s > len(buf):
                    raise ValueError("documents.bin truncated in string data")
                s = buf[pos:pos+length_s].tobytes().decode("utf-8")
                pos += length_s
                return s
            return ""

        def read_token_triples() -> list[str, int, int]:
            nonlocal pos
            if pos + 4 > len(buf):
                raise ValueError("documents.bin truncated before token count")
            (count,) = struct.unpack_from("<I", buf, pos)
            pos += 4

            tokens = []
            for _ in range(count):
                if pos + 4 > len(buf):
                    raise ValueError("documents.bin truncated before stem length")
                (stem_len,) = struct.unpack_from("<I", buf, pos)
                pos += 4

                if pos + stem_len > len(buf):
                    raise ValueError("documents.bin truncated in stem bytes")
                stem = buf[pos:pos+stem_len].tobytes().decode("utf-8") if stem_len else ""
                pos += stem_len

                if pos + 16 > len(buf):
                    raise ValueError("documents.bin truncated before token offsets")
                start, end = struct.unpack_from("<QQ", buf, pos)
                pos += 16

                tokens.append((stem, start, end))

            return tokens

        doc_id = read_string()
        url = read_string()
        title = read_string()
        body = read_string()

        title_tokens = read_token_triples()
        body_tokens = read_token_triples()

        return Document(
            id=doc_id,
            url=url,
            title=title,
            body=body,
            title_tokens=title_tokens,
            body_tokens=body_tokens
        )
