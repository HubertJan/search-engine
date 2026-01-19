from datasets import (
    Dataset,
    DatasetDict,
    Features,
    Sequence,
    Value,
)
import logging
import pandas as pd
from tqdm import tqdm

from search_engine.ltr import FeatureExtractor, FEATURE_NAMES

logger = logging.getLogger("DatasetProcessing")
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


def filter_group(group):
    top_ranks = group[group['rank'].between(1, 10)]
    high_ranks = group[group['rank'].between(80, 100)]
    if not high_ranks.empty:
        high_rank_sample = high_ranks.sample(n=1)
    else:
        high_rank_sample = pd.DataFrame(columns=group.columns)
    return pd.concat([top_ranks, high_rank_sample])


def create_train_dataset(output_file: str) -> None:
    logger.info("Reading query file...")
    df_queries = pd.read_csv(
        "msmarco-data/msmarco-doctrain-queries.tsv",
        sep="\t",
        header=None,
        names=["query_id", "query"]
    )
    logger.info("Reading query file completed.")

    logger.info("Reading rankings file...")
    df_ranks = pd.read_csv(
        "msmarco-data/msmarco-doctrain-top100.tsv",
        sep=r"\s+",
        header=None,
        names=["query_id", "dummy", "doc_id", "rank", "score", "algorithm"]
    )
    df_ranks = df_ranks.drop(columns=["dummy", "score", "algorithm"])
    df_ranks["doc_id"] = df_ranks["doc_id"].str[1:].astype(int)
    logger.info("Reading rankings file completed.")

    logger.info("Selecting ranks for training...")
    df_ranks = df_ranks.groupby('query_id', group_keys=False).apply(filter_group)
    logger.info("Selecting ranks for training completed.")

    logger.info("Reading documents file...")
    df_docs = pd.read_csv(
        "msmarco-data/msmarco-docs.tsv",
        sep="\t",
        header=None,
        names=["doc_id", "url", "title", "body"]
    )
    df_docs["doc_id"] = df_docs["doc_id"].str[1:].astype(int)
    logger.info("Reading documents file completed.")

    logger.info("Merging dataframes...")
    merged = df_queries.merge(df_ranks, on="query_id") \
                       .merge(df_docs, on="doc_id")
    merged = merged.drop(columns=["query_id", "doc_id"])
    logger.info("Merging dataframes completed.")

    logger.info("Saving train datasets...")
    merged.to_csv(output_file, sep="\t", index=False)



def create_dataset_features(input_file: str, output_file: str) -> None:
    logger.info("Reading input file...")
    df_ranks = pd.read_csv(input_file, sep=r"\t")
    logger.info("Reading input file completed.")

    feature_extractor = FeatureExtractor()

    for f in FEATURE_NAMES:
        df_ranks[f] = None

    for query, group in tqdm(
        df_ranks.groupby("query", sort=False),
        total=df_ranks["query"].nunique(),
        desc="Processing queries",
        unit="query"
    ):
        urls = group["url"].tolist()
        titles = group["title"].tolist()
        bodies = group["body"].tolist()

        features = feature_extractor.get_features(query, urls, titles, bodies)

        for f in FEATURE_NAMES:
            df_ranks.loc[group.index, f] = features[f]

    df_ranks[FEATURE_NAMES] = df_ranks[FEATURE_NAMES].astype(float)
    df_ranks = df_ranks.drop(columns=["url", "title", "body"])

    df_ranks.to_csv(output_file, sep="\t", index=False)



def preprocess_train_dataset(input_file: str, output_file: str) -> None:
    logger.info("Reading input file...")
    df = pd.read_csv(input_file, sep=r"\t")
    logger.info("Reading input file completed.")

    logger.info("Processing input file...")
    grouped = []
    for _, group in tqdm(
        df.groupby("query"),
        total=df["query"].nunique(),
        desc="Collecting features"
    ):
        if len(group) == 11:
            grouped.append({
                "features": group[FEATURE_NAMES].values.tolist(),
                "labels": group["rank"].tolist()
            })
    logger.info("Processing input file completed.")

    logger.info("Creating and shuffling dataset...")
    features = Features({
        "features": Sequence(Sequence(Value("float32"))),
        "labels": Sequence(Value("float32"))
    })
    dataset = Dataset.from_list(grouped, features=features)
    dataset = dataset.with_format("torch")
    dataset = dataset.shuffle(seed=42)
    logger.info("Creating and shuffling dataset completed.")

    logger.info("Splitting the dataset...")
    train_test = dataset.train_test_split(test_size=0.2)
    val_test = train_test["test"].train_test_split(test_size=0.5)
    data_dict = DatasetDict({
        "train": train_test["train"],
        "validation": val_test["train"],
        "test": val_test["test"]
    })
    logger.info("Splitting the dataset completed.")

    logger.info("Saving the dataset...")
    data_dict.save_to_disk(output_file)



if __name__ == "__main__":
    # create_train_dataset(
    #     output_file="msmarco-data/msmarco-doctrain.tsv"
    # )
    
    # create_dataset_features(
    #     input_file="msmarco-data/msmarco-doctrain.tsv",
    #     output_file="msmarco-data/msmarco-doctrain-features.tsv"
    # )

    # preprocess_train_dataset(
    #     input_file="test.tsv",
    #     output_file="msmarco-doctrain-processed"
    # )

    preprocess_train_dataset(
        input_file="msmarco-data/msmarco-doctrain-features.tsv",
        output_file="msmarco-data/msmarco-doctrain-features-processed"
    )
