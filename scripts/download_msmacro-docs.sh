#!/bin/sh

curl https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-docs.tsv.gz > msmarco-docs.tsv.gz

gunzip msmarco-docs.tsv.gz