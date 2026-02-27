#!/bin/bash -eux
#SBATCH --job-name=se-ds
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=julian.berg@student.hpi.de
#SBATCH --output=se-ds-%j.log # %j is job id

cd ~/search-engine
uv run src/search_engine/ltr/data/dataset_builder.py
