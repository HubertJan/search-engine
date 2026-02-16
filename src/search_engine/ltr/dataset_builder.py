from datasets import (
    Dataset,
    DatasetDict,
    Features,
    Sequence,
    Value,
)
import json
import logging
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from search_engine.ltr import FeatureExtractor
from search_engine_core import Document, InvertedIndex


logger = logging.getLogger("DatasetProcessing")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


class DatasetBuilder():
    def __init__(
        self,
        query_data_path: Path,
        ranking_data_path: Path,
        inverted_index_path: Path,
        doc_id_path: Path,
        build_doc_id_map: bool = True,
    ) -> None:
        self.inverted_indexes: list[InvertedIndex]  = [
            InvertedIndex(tiered_index_path)
            for tiered_index_path in sorted(inverted_index_path.iterdir())
        ]
        self.feature_extractor: FeatureExtractor    = FeatureExtractor()
        self.query_data_path: Path                  = query_data_path
        self.ranking_data_path: Path                = ranking_data_path
        self.doc_id_path: Path                      = doc_id_path
        self.doc_id_map: dict[int, tuple[int, int]] = self._init_doc_id_map(build_doc_id_map)


    def _init_doc_id_map(self, build_doc_id_map):
        if not build_doc_id_map:
            with self.doc_id_path.open("r", encoding="utf-8") as f:
                return json.load(f)

        doc_id_map = {}
        for tier, index in enumerate(self.inverted_indexes, start=1):
            for doc_idx in tqdm(
                range(index.num_documents),
                desc=f"Collecting Documents for Tier {tier}",
            ):
                doc = index.get_document(doc_idx)
                doc_id_map[int(doc.id[1:])] = (tier, doc_idx)

        with open(self.doc_id_path, "w", encoding="utf-8") as f:
            json.dump(doc_id_map, f, indent=4)

        return doc_id_map


    def get_document(self, doc_id: int) -> Document:
        index_tier, doc_idx = self.doc_id_map[doc_id]
        return self.inverted_indexes[index_tier].get_document(doc_idx)


    def build_data_dict(self) -> DatasetDict:
        df_train, df_validation, df_test = self._build_split_dfs()

        logger.info("Building train dataset...")
        ds_train = self._build_dataset(df_train, 11)
        logger.info("Building train dataset completed.")

        logger.info("Building validation dataset...")
        ds_validation = self._build_dataset(df_validation, 11)
        logger.info("Building validation dataset completed.")

        logger.info("Building test dataset...")
        ds_test = self._build_dataset(df_test, 100)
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
        is_test_split: bool
    ) -> pd.DataFrame:
        def select_ranks(group: pd.DataFrame) -> pd.DataFrame:
            top = group[group["rank"].between(1, 10)]
            for low, high in ((81, 100), (11, 80)):
                candidates = group[group["rank"].between(low, high)]
                if not candidates.empty:
                    extra = candidates.sample(n=1)
                    return pd.concat([top, extra])
            return top

        relevant = df_rankings[
            df_rankings["query_id"].isin(df_queries["query_id"])
        ]
        filtered = (
            relevant.groupby("query_id", group_keys=False).apply(select_ranks)
            if not is_test_split
            else relevant
        )

        return (
            df_queries
            .merge(filtered, on="query_id", how="inner")
            .drop(columns=["query_id",])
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
        test_queries, validation_queries = train_test_split(
            validation_test_queries,
            test_size=validation_split,
            random_state=random_state,
            shuffle=True
        )
        logger.info("Generating validation/test split completed.")

        logger.info("Reading rankings file...")
        df_rankings = pd.read_csv(
            self.ranking_data_path,
            sep=r"\s+",
            header=None,
            names=["query_id", "dummy", "doc_id", "rank", "score", "algorithm"],
        )
        df_rankings = df_rankings.drop(columns=["dummy", "score", "algorithm"])
        df_rankings["doc_id"] = df_rankings["doc_id"].str[1:].astype(int)
        logger.info("Reading rankings file completed.")

        logger.info("Merging queries and rankings for train split...")
        df_train = self._merge_query_rankings(train_queries, df_rankings, False)
        logger.info("Merging queries and rankings for train split completed.")

        logger.info("Merging queries and rankings for validation split...")
        df_validation = self._merge_query_rankings(validation_queries, df_rankings, False)
        logger.info("Merging queries and rankings for validation split completed.")

        logger.info("Merging queries and rankings for test split...")
        df_test = self._merge_query_rankings(test_queries, df_rankings, True)
        logger.info("Merging queries and rankings for test split completed.")

        return df_train, df_validation, df_test


    def _build_dataset(self, split_df: pd.DataFrame, num_queries: int) -> Dataset:
        grouped = []
        for query, group in tqdm(
            split_df.groupby("query", sort=False),
            total=split_df["query"].nunique(),
            desc="Collecting input features"
        ):
            if len(group) == num_queries:
                group = group.sort_values("rank")
                docs = [self.get_document(doc_id) for doc_id in group["doc_id"]]
                grouped.append(
                    {
                        "features": self.feature_extractor.get_feature_tensor(query, docs),
                        "labels": group["rank"].tolist(),
                    }
                )
        features = Features({
            "features": Sequence(Sequence(Value("float32"))),
            "labels": Sequence(Value("int64")),
        })
        dataset = Dataset.from_list(grouped, features=features)
        dataset = dataset.with_format("torch")
        dataset = dataset.shuffle(seed=42)

        return dataset


if __name__ == "__main__":
    ds_builder = DatasetBuilder(
        query_data_path=Path(__file__).parents[3] / "msmarco-data" / "queries.doctrain.tsv",
        ranking_data_path=Path(__file__).parents[3] / "indexes" / "...",
        inverted_index_path=Path(__file__).parents[3] / "indexes" / "msmarco_index",
        doc_id_path=Path(__file__).parents[3] / "msmarco-data" / "msmarco-doc-ids.json"
    )
    data_dict = ds_builder.build_data_dict()
    data_dict.save_to_disk(Path(__file__).parents[3] / "msmarco-data" / "msmarco-doctrain")