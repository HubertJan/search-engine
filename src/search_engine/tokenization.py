import json
from enum import StrEnum
from tqdm import tqdm
import nltk
from nltk.stem import SnowballStemmer
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer

try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')

stemmer = SnowballStemmer("english")
tokenizer = RegexpTokenizer(r'\b\w+\b')
stop_words = set(stopwords.words('english'))


class DocumentField(StrEnum):
    TITLE = "title"
    BODY = "body"

    def to_int(self) -> int:
        match self:
            case DocumentField.TITLE:
                return 0
            case DocumentField.BODY:
                return 1


def tokenize_stem_nltk(text: str) -> list[str]:
    text_lower = text.lower()
    raw_tokens = tokenizer.tokenize(text_lower)
    filtered_tokens = [t for t in raw_tokens if t not in stop_words]
    stemmed_tokens = [stemmer.stem(t) for t in filtered_tokens]
    return stemmed_tokens


def tokenize_and_save(
    input_path,
    output_path,
    max_docs=None,
):
    docs_by_id = {}
    total_items = max_docs * 2 if max_docs is not None else None

    with open(output_path, "w", encoding="utf-8") as out_f:
        doc_iterator = iter_docs(input_path, max_docs=max_docs)
        for text, context in tqdm(
            doc_iterator,
            desc="Processing",
            total=total_items,
        ):
            (doc_id, url, field) = context
            tokens = tokenize_stem_nltk(text)
            
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = {
                    "id": doc_id,
                    "url": url,
                    "title": None,
                    "body": None,
                }
            docs_by_id[doc_id][field.value] = tokens

            doc_data = docs_by_id[doc_id]
            if doc_data["title"] is not None and doc_data["body"] is not None:
                json.dump(doc_data, out_f, ensure_ascii=False)
                out_f.write("\n")
                del docs_by_id[doc_id]


def iter_docs(file_path: str, max_docs: int | None = None):
    with open(file_path, "r", encoding="utf-8") as file:
        for doc_idx, line in enumerate(file):
            if max_docs is not None and doc_idx >= max_docs:
                break
            row = line.rstrip("\n").split("\t", 3)
            if len(row) != 4:
                continue
            yield row[2], (doc_idx, row[1], DocumentField.TITLE)
            yield row[3], (doc_idx, row[1], DocumentField.BODY)


def iter_tokenized_docs(file_path: str, document_limit: int | None = None):
    total_texts = (document_limit * 2) if document_limit is not None else None
    with tqdm(total=total_texts, desc="Tokenizing texts", unit="str") as pbar:
        doc_iterator = iter_docs(file_path, max_docs=document_limit)
        for text, context in doc_iterator:
            (doc_idx, _, field) = context
            
            tokens = tokenize_stem_nltk(text)
            
            for offset, token_str in enumerate(tokens):
                yield doc_idx, field, offset, token_str

            pbar.update(1)


def tokenize_with_lemmas(text: str) -> list[str]:
    return tokenize_stem_nltk(text)
