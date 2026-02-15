from datasets import (
    load_from_disk,
    Dataset,
    DatasetDict,
    Features,
    Sequence,
    Value,
)
import logging
from multiprocessing import Pool
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from search_engine.ltr import FeatureExtractor, FEATURE_NAMES
from search_engine_core import Document, Tokenizer, DocumentTokens

logger = logging.getLogger("DatasetProcessing")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


_feature_extractor = None
_tokenizer = None

def init_worker():
    global _feature_extractor
    global _tokenizer
    _feature_extractor = FeatureExtractor()
    _tokenizer = Tokenizer()


def process_query_group(args):
    query, group, feature_names = args
    global _feature_extractor

    urls = group["url"].tolist()
    titles = group["title"].tolist()
    bodies = group["body"].tolist()

    documents = list()
    for url, title, body in zip(urls, titles, bodies):
        documents.append(
            Document(
                id="",
                url=url,
                title=title,
                body=body,
                title_tokens=[token.stemmed for token in _tokenizer.tokenize(title)],
                body_tokens=[token.stemmed for token in _tokenizer.tokenize(body)]
            )
        )

    features = _feature_extractor.get_features(query, urls, titles, bodies)
    group = group.drop(columns=["url", "title", "body"])

    for f in feature_names:
        group[f] = features[f]

    return group


def filter_group(group):
    top_ranks = group[group["rank"].between(1, 10)]
    high_ranks = group[group["rank"].between(80, 100)]
    if not high_ranks.empty:
        high_rank_sample = high_ranks.sample(n=1)
    else:
        high_rank_sample = pd.DataFrame(columns=group.columns)
    return pd.concat([top_ranks, high_rank_sample])


def create_train_test_datasets(
    train_output_file: str,
    test_output_file: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> None:
    logger.info("Reading query file...")
    df_queries = pd.read_csv(
        "msmarco-data/msmarco-doctrain-queries.tsv",
        sep="\t",
        header=None,
        names=["query_id", "query"],
    )
    logger.info("Reading query file completed.")

    logger.info("Splitting queries into train/test...")
    train_queries, test_queries = train_test_split(
        df_queries, test_size=test_size, random_state=random_state, shuffle=True
    )
    logger.info("Splitting queries completed.")

    logger.info("Reading rankings file...")
    df_ranks = pd.read_csv(
        "msmarco-data/msmarco-doctrain-top100.tsv",
        sep=r"\s+",
        header=None,
        names=["query_id", "dummy", "doc_id", "rank", "score", "algorithm"],
    )
    df_ranks = df_ranks.drop(columns=["dummy", "score", "algorithm"])
    df_ranks["doc_id"] = df_ranks["doc_id"].str[1:].astype(int)
    logger.info("Reading rankings file completed.")

    logger.info("Reading documents file...")
    df_docs = pd.read_csv(
        "msmarco-data/msmarco-docs.tsv",
        sep="\t",
        header=None,
        names=["doc_id", "url", "title", "body"],
    )
    df_docs["doc_id"] = df_docs["doc_id"].str[1:].astype(int)
    logger.info("Reading documents file completed.")

    # ----------------- Build train dataset -----------------
    logger.info("Building train dataset...")

    df_train_ranks = df_ranks[df_ranks["query_id"].isin(train_queries["query_id"])]
    df_train_ranks = df_train_ranks.groupby("query_id", group_keys=False).apply(
        filter_group
    )

    merged_train = (
        train_queries.merge(df_train_ranks, on="query_id")
        .merge(df_docs, on="doc_id")
        .drop(columns=["query_id", "doc_id"])
    )
    merged_train.to_csv(train_output_file, sep="\t", index=False)
    logger.info("Saved train dataset.")

    # ----------------- Build test dataset -----------------
    logger.info("Building test dataset...")

    df_test_ranks = df_ranks[df_ranks["query_id"].isin(test_queries["query_id"])]

    merged_test = (
        test_queries.merge(df_test_ranks, on="query_id")
        .merge(df_docs, on="doc_id")
        .drop(columns=["query_id", "doc_id"])
    )
    merged_test.to_csv(test_output_file, sep="\t", index=False)
    logger.info("Saved test dataset.")


def create_dataset_features(
    input_file: str, output_file: str, n_processes: int = 126
) -> None:
    logger.info("Reading input file...")
    df_ranks = pd.read_csv(input_file, sep=r"\t")
    logger.info("Reading input file completed.")

    for f in FEATURE_NAMES:
        df_ranks[f] = None

    groups = [
        (query, group.copy(), FEATURE_NAMES)
        for query, group in df_ranks.groupby("query", sort=False)
    ]
    del df_ranks

    write_header = True

    with Pool(processes=n_processes, initializer=init_worker) as pool:
        for result in tqdm(
            pool.imap(process_query_group, groups),
            total=len(groups),
            desc="Processing queries",
        ):
            result[FEATURE_NAMES] = result[FEATURE_NAMES].astype(float)

            result.to_csv(
                output_file,
                sep="\t",
                index=False,
                mode="w" if write_header else "a",
                header=write_header,
            )

            write_header = False


def preprocess_train_dataset(
    input_file: str, output_file: str, split: bool, num_queries: int
) -> None:
    logger.info("Reading input file...")
    df = pd.read_csv(input_file, sep=r"\t")
    logger.info("Reading input file completed.")

    logger.info("Processing input file...")
    grouped = []
    for _, group in tqdm(
        df.groupby("query"), total=df["query"].nunique(), desc="Collecting features"
    ):
        if len(group) == num_queries:
            grouped.append(
                {
                    "features": group[FEATURE_NAMES].values.tolist(),
                    "labels": group["rank"].tolist(),
                }
            )
    logger.info("Processing input file completed.")

    logger.info("Creating and shuffling dataset...")
    features = Features(
        {
            "features": Sequence(Sequence(Value("float32"))),
            "labels": Sequence(Value("float32")),
        }
    )
    dataset = Dataset.from_list(grouped, features=features)
    dataset = dataset.with_format("torch")
    dataset = dataset.shuffle(seed=42)
    logger.info("Creating and shuffling dataset completed.")

    if split:
        logger.info("Splitting the dataset...")
        validation_test = dataset.train_test_split(test_size=0.5)
        data_dict = DatasetDict(
            {"validation": validation_test["train"], "test": validation_test["test"]}
        )
        logger.info("Splitting the dataset completed.")
    else:
        data_dict = DatasetDict({"train": dataset})

    logger.info("Saving the dataset...")
    data_dict.save_to_disk(output_file)


def merge_data_dicts(
    train_path: str, validation_test_path: str, output_path: str
) -> None:
    logger.info("Reading train dataset...")
    train_data_dict = load_from_disk(train_path)
    logger.info("Reading train dataset completed.")

    logger.info("Reading validation/test dataset...")
    validation_test_data_dict = load_from_disk(validation_test_path)
    logger.info("Reading validation/test completed.")

    data_dict = DatasetDict(
        {
            "train": train_data_dict["train"],
            "validation": validation_test_data_dict["validation"],
            "test": validation_test_data_dict["test"],
        }
    )

    data_dict.save_to_disk(output_path)


if __name__ == "__main__":
    # create_train_test_datasets(
    #     train_output_file="msmarco-data/msmarco-doctrain-train.tsv",
    #     test_output_file="msmarco-data/msmarco-doctrain-validation-test.tsv"
    # )

    # create_dataset_features(
    #     input_file="msmarco-data/msmarco-doctrain-train.tsv",
    #     output_file="msmarco-data/msmarco-doctrain-train-features.tsv"
    # )

    create_dataset_features(
        input_file="msmarco-data/msmarco-doctrain-validation-test.tsv",
        output_file="msmarco-data/msmarco-doctrain-validation-test-features.tsv",
    )

    # preprocess_train_dataset(
    #     input_file="msmarco-data/msmarco-doctrain-train-features.tsv",
    #     output_file="msmarco-data/msmarco-doctrain-train-tensors",
    #     split=False,
    #     num_queries=11,
    # )

    # preprocess_train_dataset(
    #     input_file="msmarco-data/msmarco-doctrain-validation-test-features.tsv",
    #     output_file="msmarco-data/msmarco-doctrain-validation-test-tensors",
    #     split=True,
    #     num_queries=100
    # )

    # merge_data_dicts(
    #     train_path="msmarco-data/msmarco-doctrain-train-tensors",
    #     validation_test_path="msmarco-data/msmarco-doctrain-validation-test-tensors",
    #     output_path="msmarco-data/msmarco-doctrain-tensors"
    # )
