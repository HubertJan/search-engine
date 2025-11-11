#!/bin/bash -eux
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=julian.berg@student.hpi.de
#SBATCH --output=job-tokenize-msmarco-%j.log # %j is job id

cd ~/search-engine
uv run src/search_engine/tokenize_msmarco.py