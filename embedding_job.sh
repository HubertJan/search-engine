#!/bin/bash -eux
#SBATCH --job-name=se-embedding
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=julian.berg@student.hpi.de
#SBATCH --output=embedding-%j.log # %j is job id

cd ~/search-engine
uv run src/search_engine/embedder.py
