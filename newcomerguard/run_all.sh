#!/usr/bin/env bash
# Runs the whole CPU pipeline in order. Stops at the first error.
set -e
python s1_prepare.py --raw data/raw      # 1 data -> newcomers + churn labels
python s2_graph.py                       # 2 network + SNA features + graph.gexf for Gephi
python s3_train.py                       # 3 churn models + result graphs
python s4_mentors.py                     # 4 mentor matching + evaluation
python s6_agent.py --split test --n 100 --llm none   # 6 agent (template writer; use --llm hf/ollama later)
python make_ppt.py                       # final presentation from your real numbers
