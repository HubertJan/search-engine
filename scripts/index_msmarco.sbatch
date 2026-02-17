#!/bin/bash
#SBATCH --account=sci-herbrich
#SBATCH --job-name=index-msmarco
#SBATCH --partition=cpu-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=data/submitit/%j_index.out
#SBATCH --error=data/submitit/%j_index.err

set -euo pipefail

pwd

# Activate virtualenv if present
if [ -f .venv/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

echo "Indexing data/msmarco-docs.tsv -> data/msmarco_docs_index"
mkdir -p data

python -u - <<'PY'
from search_engine_core import build_tiered_index

build_tiered_index(
    filename='data/msmarco-docs.tsv',
    index_dir='data/msmarco_docs_index',
    percentiles=[],
    verbose=True,
)
PY

echo "Indexing finished. Index saved to data/msmarco_docs_index"

exit 0
