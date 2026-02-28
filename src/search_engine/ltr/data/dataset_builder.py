from datasets import (
    Dataset,
    DatasetDict,
    Features,
    Sequence,
    Value,
)
import json
import logging
from multiprocessing import Pool
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from search_engine_core import InvertedIndex

from search_engine.ltr.features.feature_extractor import FeatureExtractor, FeatureEmbedder


logger = logging.getLogger("DatasetProcessing")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

_worker_index = None
_worker_fe = None
_worker_map = None


def _load_map(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _init_worker(inverted_index_path, docid_map_path, doc_embeddings_path, query_embeddings_path):
    global _worker_index, _worker_fe, _worker_map

    _worker_index = InvertedIndex(str(inverted_index_path))
    _worker_fe = FeatureExtractor(
        embedder=FeatureEmbedder(
            docid_map_path=docid_map_path,
            doc_embeddings_path=doc_embeddings_path,
            query_embeddings_path=query_embeddings_path
        )
    )
    _worker_map = _load_map(docid_map_path)


def _process_query_group(args):
    query, group_df, num_docs = args
    global _worker_index, _worker_fe, _worker_map

    if len(group_df) != num_docs:
        return None

    try:
        docs = [
            _worker_index.get_document(_worker_map[doc_id])
            for doc_id in group_df["doc_id"]
        ]
    except KeyError:
        return None

    return {
        "features": _worker_fe.get_feature_tensor(query, docs).tolist(),
        "labels": group_df["label"].astype("float32").tolist(),
    }


class DatasetBuilder():
    def __init__(
        self,
        query_data_path: Path,
        ranking_data_path: Path,
        qrels_data_path: Path,
        inverted_index_path: Path,
        docid_map_path: Path,
        doc_embeddings_path: Path,
        query_embeddings_path: Path,
    ) -> None:
        self.inverted_index_path: Path    = inverted_index_path
        self.query_data_path: Path        = query_data_path
        self.ranking_data_path: Path      = ranking_data_path
        self.qrels_data_path: Path        = qrels_data_path
        self.doc_id_map: dict[int, int]   = _load_map(docid_map_path)
        self.docid_map_path: Path         = docid_map_path
        self.doc_embeddings_path: Path    = doc_embeddings_path
        self.query_embeddings_path: Path  = query_embeddings_path


    @staticmethod
    def _load_query_embeddings(path: Path, dtype: str = "float64") -> dict[str, np.ndarray]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            q: np.array(emb, dtype=dtype)
            for q, emb in data.items()
        }

    def build_data_dict(self, num_proc: int = 16) -> DatasetDict:
        df_train, df_validation, df_test = self._build_split_dfs()

        logger.info("Building validation dataset...")
        ds_validation = self._build_dataset(df_validation, 12, num_proc)
        logger.info("Building validation dataset completed.")

        logger.info("Building train dataset...")
        ds_train = self._build_dataset(df_train, 12, num_proc)
        logger.info("Building train dataset completed.")

        logger.info("Building test dataset...")
        ds_test = self._build_dataset(df_test, 100, num_proc)
        logger.info("Building test dataset completed.")

        return DatasetDict({
            "train": ds_train,
            "validation": ds_validation,
            "test": ds_test,
        })


    @staticmethod
    def _merge_query_rankings(
        df_queries: pd.DataFrame,
        df_rankings: pd.DataFrame,
        df_qrels: pd.DataFrame,
    ) -> pd.DataFrame:
        qrels_map = df_qrels.groupby("query_id")["doc_id"].first().to_dict()

        relevant = df_rankings[
            df_rankings["query_id"].isin(df_queries["query_id"])
        ]

        rows = []
        for qid, group in relevant.groupby("query_id"):
            if qid not in qrels_map:
                continue

            pos_doc_id = qrels_map[qid]

            top_candidates = group[group["rank"].between(1, 10)]
            if pos_doc_id in top_candidates["doc_id"].values:
                top_candidates = group[group["rank"].between(1, 11)]

            hard_negatives = top_candidates[top_candidates["doc_id"] != pos_doc_id]["doc_id"].tolist()

            easy_negative_pool = group[group["rank"].between(81, 100)]
            easy_negative_pool = easy_negative_pool[easy_negative_pool["doc_id"] != pos_doc_id]

            if len(hard_negatives) < 10 or len(easy_negative_pool) < 1:
                continue

            hard_negatives = hard_negatives[:10]
            easy_negative = easy_negative_pool.sample(n=1, random_state=42)["doc_id"].tolist()

            rows.append({"query_id": qid, "doc_id": pos_doc_id, "label": 1})
            for doc_id in hard_negatives:
                rows.append({"query_id": qid, "doc_id": doc_id, "label": 0})
            for doc_id in easy_negative:
                rows.append({"query_id": qid, "doc_id": doc_id, "label": 0})

        result_df = pd.DataFrame(rows)
        return (
            df_queries
            .merge(result_df, on="query_id", how="inner")
            .drop(columns=["query_id"])
        )


    @staticmethod
    def _merge_query_rankings_test(
        df_queries: pd.DataFrame,
        df_rankings: pd.DataFrame,
        df_qrels: pd.DataFrame,
    ) -> pd.DataFrame:
        qrels_map = df_qrels.groupby("query_id")["doc_id"].first().to_dict()

        relevant = df_rankings[
            df_rankings["query_id"].isin(df_queries["query_id"])
        ]

        rows = []
        for qid, group in relevant.groupby("query_id"):
            pos_doc_id = qrels_map.get(qid)
            group_sorted = group.sort_values("rank", ascending=True)

            doc_ids = group_sorted["doc_id"].tolist()

            if pos_doc_id is not None and pos_doc_id not in doc_ids:
                doc_ids = doc_ids[:-1] + [pos_doc_id]

            for doc_id in doc_ids:
                label = 1 if doc_id == pos_doc_id else 0
                rows.append({"query_id": qid, "doc_id": doc_id, "label": label})

        result_df = pd.DataFrame(rows)
        return (
            df_queries
            .merge(result_df, on="query_id", how="inner")
            .drop(columns=["query_id"])
        )


    def _build_split_dfs(
        self,
        validation_split: float = 0.1,
        test_split: float = 0.1,
        random_state: int = 42
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        logger.info("Reading query file...")
        df_queries = pd.read_csv(
            self.query_data_path,
            sep="\t",
            header=None,
            names=["query_id", "query"],
        )
        logger.info("Reading query file completed.")

        logger.info("Generating test split...")
        train_queries, validation_test_queries = train_test_split(
            df_queries,
            test_size=validation_split + test_split,
            random_state=random_state,
            shuffle=True
        )
        logger.info("Generating test split completed.")

        logger.info("Generating validation/test split...")
        validation_queries, test_queries = train_test_split(
            validation_test_queries,
            test_size=test_split / (test_split + validation_split),
            random_state=random_state,
            shuffle=True
        )
        logger.info("Generating validation/test split completed.")

        logger.info(f"Train Split - {len(train_queries)} queries")
        logger.info(f"Validation Split - {len(validation_queries)} queries")
        logger.info(f"Test Split - {len(test_queries)} queries")

        logger.info("Reading rankings file...")
        df_rankings = pd.read_csv(
            self.ranking_data_path,
            sep=r"\s+",
            header=None,
            names=["query_id", "dummy", "doc_id", "rank", "score", "algorithm"],
        )
        df_rankings = df_rankings.drop(columns=["dummy", "score", "algorithm"])
        logger.info("Reading rankings file completed.")

        logger.info("Reading qrels file...")
        df_qrels = pd.read_csv(
            self.qrels_data_path,
            sep=r"\s+",
            header=None,
            names=["query_id", "dummy", "doc_id", "relevance"],
        )
        df_qrels = df_qrels.drop(columns=["dummy", "relevance"])
        logger.info("Reading qrels file completed.")

        logger.info("Merging queries and rankings for train split...")
        df_train = self._merge_query_rankings(train_queries, df_rankings, df_qrels)
        logger.info("Merging queries and rankings for train split completed.")

        logger.info("Merging queries and rankings for validation split...")
        df_validation = self._merge_query_rankings(validation_queries, df_rankings, df_qrels)
        logger.info("Merging queries and rankings for validation split completed.")

        logger.info("Merging queries and rankings for test split...")
        df_test = self._merge_query_rankings_test(test_queries, df_rankings, df_qrels)
        logger.info("Merging queries and rankings for test split completed.")

        return df_train, df_validation, df_test


    def _build_dataset(
        self,
        split_df: pd.DataFrame,
        num_docs: int,
        num_proc: int = 1
    ) -> Dataset:
        grouped_items = list(split_df.groupby("query", sort=False))
        worker_args = [
            (query, group, num_docs)
            for query, group in grouped_items
        ]

        logger.info(f"Found {len(grouped_items)} queries for the current split.")

        with Pool(
            processes=num_proc,
            initializer=_init_worker,
            initargs=(
                self.inverted_index_path,
                self.docid_map_path,
                self.doc_embeddings_path,
                self.query_embeddings_path
            ),
        ) as pool:
            results = list(
                tqdm(
                    pool.imap(_process_query_group, worker_args),
                    total=len(worker_args),
                    desc="Collecting input features"
                )
            )

        grouped = [r for r in results if r is not None]
        logger.info(f"Collected {len(grouped)} valid query groups.")

        features = Features({
            "features": Sequence(Sequence(Value("float32"))),
            "labels": Sequence(Value("float32")),
        })

        dataset = Dataset.from_list(grouped, features=features)
        dataset = dataset.with_format("torch")
        dataset = dataset.shuffle(seed=42)

        return dataset


if __name__ == "__main__":
    ds_builder = DatasetBuilder(
        query_data_path=Path(__file__).parents[4] / "msmarco-data" / "msmarco-doctrain-queries.tsv",
        ranking_data_path=Path(__file__).parents[4] / "msmarco-data" / "msmarco-doctrain-top100.tsv",
        qrels_data_path=Path(__file__).parents[4] / "msmarco-data" / "msmarco-doctrain-qrels.tsv",
        inverted_index_path=Path(__file__).parents[4] / "indexes" / "msmarco_index",
        docid_map_path=Path(__file__).parents[4] / "msmarco-data" / "msmarco-doc-ids.json",
        doc_embeddings_path=Path(__file__).parents[4] / "msmarco-data" / "msmarco_full_embeddings.npy",
        query_embeddings_path=Path(__file__).parents[4] / "msmarco-data" / "msmarco-query-embeddings.json",
    )
    data_dict = ds_builder.build_data_dict(num_proc=16)
    data_dict.save_to_disk(Path(__file__).parents[4] / "msmarco-data" / "msmarco-doctrain-ltr-full")
