import torch
from inverted_index.se_tokenizer import SETokenizer
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FEATURE_NAMES = [
    "bm25_url",
    "bm25_title",
    "bm25_body",
    "tfidf_cosine",
    "num_matched_terms",
    "frac_matched_terms",
    "first_occurence_title",
    "first_occurence_body",
    "exact_phrase_match",
    "bigram_coverage",
    "title_length",
    "body_length",
    "url_depth",
]


class FeatureExtractor:
    def __init__(self):
        self.tokenizer = SETokenizer()

    def get_features(
        self, query: str, urls: list[str], titles: list[str], bodies: list[str]
    ):
        tokenized_query = [token.stemmed for token in self.tokenizer.tokenize(query)]
        tokenized_urls = self.tokenize_inputs(urls)
        tokenized_titles = self.tokenize_inputs(titles)
        tokenized_bodies = self.tokenize_inputs(bodies)

        return {
            "bm25_url": self.get_bm25(tokenized_query, tokenized_urls),
            "bm25_title": self.get_bm25(tokenized_query, tokenized_titles),
            "bm25_body": self.get_bm25(tokenized_query, tokenized_bodies),
            "tfidf_cosine": self.get_tfidf_cosine(
                tokenized_query, tokenized_titles, tokenized_bodies
            ),
            "num_matched_terms": self.get_num_matched_terms(
                tokenized_query, tokenized_titles, tokenized_bodies
            ),
            "frac_matched_terms": self.get_frac_matched_terms(
                tokenized_query, tokenized_titles, tokenized_bodies
            ),
            "first_occurence_title": self.get_first_occurence(
                tokenized_query, tokenized_titles
            ),
            "first_occurence_body": self.get_first_occurence(
                tokenized_query, tokenized_bodies
            ),
            "exact_phrase_match": self.get_exact_phrase_match(
                tokenized_query, tokenized_titles, tokenized_bodies
            ),
            "bigram_coverage": self.get_bigram_coverage(
                tokenized_query, tokenized_titles, tokenized_bodies
            ),
            "title_length": self.get_length(tokenized_titles),
            "body_length": self.get_length(tokenized_bodies),
            "url_depth": self.get_url_depth(urls),
        }

    def get_feature_tensor(
        self, query: str, urls: list[str], titles: list[str], bodies: list[str]
    ) -> torch.Tensor:
        feature_dict = self.get_features(query, urls, titles, bodies)
        return torch.tensor(
            list(zip(*[feature_dict[name] for name in FEATURE_NAMES])),
            dtype=torch.float32,
        )

    def tokenize_inputs(self, inputs: list[str]) -> list[list[str]]:
        result = []
        for input in inputs:
            tokenized = (
                self.tokenizer.tokenize(input)
                if str(input) != "nan" and input is not None
                else []
            )
            result.append([token.stemmed for token in tokenized])
        return result

    def get_bm25(self, query: list[str], tokenized_texts: list[list[str]]):
        if all(len(tokenized_text) == 0 for tokenized_text in tokenized_texts):
            return [0.0] * len(tokenized_texts)
        bm25 = BM25Okapi(tokenized_texts)
        scores = bm25.get_scores(query)
        return scores.tolist()

    def get_tfidf_cosine(
        self, query: list[str], titles: list[list[str]], bodies: list[list[str]]
    ):
        docs = [title + body for title, body in zip(titles, bodies)]

        vectorizer = TfidfVectorizer(analyzer=lambda x: x)
        tfidf_matrix = vectorizer.fit_transform(docs + [query])

        query_vec = tfidf_matrix[-1]
        doc_vecs = tfidf_matrix[:-1]

        similarities = cosine_similarity(query_vec, doc_vecs)[0]
        return similarities.tolist()

    def get_num_matched_terms(
        self, query: list[str], titles: list[list[str]], bodies: list[list[str]]
    ):
        query_set = set(query)
        matched_counts = []
        for t, b in zip(titles, bodies):
            matched = query_set.intersection(t) | query_set.intersection(b)
            matched_counts.append(len(matched))
        return matched_counts

    def get_frac_matched_terms(
        self, query: list[str], titles: list[list[str]], bodies: list[list[str]]
    ):
        query_set = set(query)
        frac_matches = []
        for t, b in zip(titles, bodies):
            matched = query_set.intersection(t) | query_set.intersection(b)
            frac_matches.append(len(matched) / len(query_set) if query_set else 0.0)
        return frac_matches

    def get_first_occurence(self, query: list[str], texts: list[list[str]]):
        query_set = set(query)
        result = []

        for text in texts:
            if text:
                idx = next(
                    (i for i, term in enumerate(text) if term in query_set), None
                )
                result.append(idx / len(text) if idx is not None else -1)
            else:
                result.append(-1)

        return result

    def get_exact_phrase_match(
        self, query: list[str], titles: list[list[str]], bodies: list[list[str]]
    ):
        docs = [title + body for title, body in zip(titles, bodies)]
        results = []

        for doc in docs:
            query_length = len(query)
            if query_length == 0 or query_length > len(doc):
                results.append(0)
                continue
            found = 0
            for i in range(len(doc) - query_length + 1):
                if doc[i : i + query_length] == query:
                    found = 1
                    break
            results.append(found)

        return results

    def get_bigram_coverage(
        self, query: list[str], titles: list[list[str]], bodies: list[list[str]]
    ):
        def bigrams(tokens):
            return list(zip(tokens, tokens[1:]))

        docs = [title + body for title, body in zip(titles, bodies)]
        result = []

        for doc in docs:
            if len(query) < 2 or len(doc) < 2:
                result.append(0)
                continue
            query_bigrams = set(bigrams(query))
            doc_bigrams = set(bigrams(doc))
            result.append(sum(1 for bg in query_bigrams if bg in doc_bigrams))

        return result

    def get_length(self, texts: list[list[str]]):
        return [len(t) for t in texts]

    def get_url_depth(self, urls: list[str]):
        return [url.count("/") for url in urls]
