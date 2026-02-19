#!/usr/bin/env bash
# Download and prepare MS MARCO document ranking train data for LTR dataset builder.
#
# Downloads:
# - msmarco-doctrain-queries.tsv.gz -> msmarco-data/queries.doctrain.tsv
# - msmarco-doctrain-top100.gz -> msmarco-data/msmarco-doctrain-top100
#
# For use with src/search_engine/ltr/dataset_builder.py (query_data_path, ranking_data_path).

set -euo pipefail

BASE_URL="https://msmarco.z22.web.core.windows.net/msmarcoranking"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MSMARCO_DATA="$REPO_ROOT/msmarco-data"

mkdir -p "$MSMARCO_DATA"
cd "$MSMARCO_DATA"

echo "Downloading msmarco-doctrain-queries.tsv.gz ..."
curl -f -sS "$BASE_URL/msmarco-doctrain-queries.tsv.gz" -o msmarco-doctrain-queries.tsv.gz
gunzip -f msmarco-doctrain-queries.tsv.gz
mv msmarco-doctrain-queries.tsv queries.doctrain.tsv
echo "Saved $MSMARCO_DATA/queries.doctrain.tsv"

echo "Downloading msmarco-doctrain-top100.gz ..."
curl -f -sS "$BASE_URL/msmarco-doctrain-top100.gz" -o msmarco-doctrain-top100.gz
gunzip -f msmarco-doctrain-top100.gz
echo "Saved $MSMARCO_DATA/msmarco-doctrain-top100"

echo "Done. Use in dataset_builder.py as:"
echo "  query_data_path=$MSMARCO_DATA/queries.doctrain.tsv"
echo "  ranking_data_path=$MSMARCO_DATA/msmarco-doctrain-top100"
