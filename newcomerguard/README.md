# NewcomerGuard

**Predict which newcomers are about to leave an online community, match them with the best mentor from the social network, and let an AI agent draft a friendly welcome.**

Built and evaluated end-to-end on the public **datascience.stackexchange.com** data dump (2014-05-13 → 2024-03-31).

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/code%20license-MIT-green.svg)](../LICENSE)
[![Data: CC BY-SA 4.0](https://img.shields.io/badge/data-CC%20BY--SA%204.0-lightgrey.svg)](https://archive.org/details/stackexchange)

---

## How it works

```
Stack Exchange XML
        │
        ▼
[1] prepare       newcomers + 14-day churn label
        │
        ▼
[2] graph         "who replied to whom" network + SNA features + Gephi export
        │
        ▼
[3] churn model   LogReg / XGBoost / XGBoost+network / GraphSAGE
        │
        ▼
[4] mentor match  topic + reciprocity + speed + activity − overload
        │
        ▼
[5] LLM           LoRA fine-tune of Qwen2.5 on real first replies
        │
        ▼
[6] agent         observe → predict → decide → find mentors → draft → safety check → log
        │
        ├──► Streamlit dashboard (live demo)
        └──► PowerPoint report (generated from the real numbers)
```

## Results (real data)

**Dataset:** 29,308 users · 159,318 events · **19,549 newcomers** · 90.8% churn ·
11,650 train / 3,883 val / 3,884 test / 132 live.

**Interaction graph:** 26,823 nodes · 71,822 edges · 508 communities ·
modularity 0.534 · average degree 4.44.

### Churn prediction (held-out test split, n = 3,884)

| Model | AUC | PR-AUC | F1 |
|---|---:|---:|---:|
| Logistic Regression (all features) | 0.664 | 0.957 | 0.967 |
| XGBoost (activity only) | 0.657 | 0.954 | 0.967 |
| **XGBoost + network features** | **0.686** | **0.961** | **0.967** |
| GraphSAGE | 0.675 | 0.962 | 0.967 |

Network features add **+0.029 AUC** over activity-only XGBoost and account for
about **33% of mean absolute SHAP importance**.

### Mentor matching (held-out test split, n = 1,500)

| Metric | NewcomerGuard | Random |
|---|---:|---:|
| hit@1 | **13.8%** | 0.3% |
| hit@3 | **24.9%** | 1.0% |
| hit@10 | **42.8%** | 3.3% |

Coverage (newcomer question has a real responder in the candidate pool): **79.9%**.
The retention odds ratio for "replied by a recommended mentor" is **1.00
(95% CI 0.58–1.74)** — this observational data shows no significant retention
effect, and the report says so.

### Agent demo

The threshold used for outreach is the **80th percentile of validation risk**
(budget rule), not the F1-optimal threshold, because churn is so imbalanced
that the F1 threshold flags almost everyone.

| Run | Newcomers | Flagged | Messages | Safety pass | Avg. words |
|---|---:|---:|---:|---:|---:|
| Agent (LangGraph) | 10 | 6 | 6 | 100% | 32 |

<p align="center">
  <img src="outputs/figures/network.png" alt="Interaction network" width="48%">
  <img src="outputs/figures/roc_all_models.png" alt="ROC curves" width="48%">
</p>

## Repository layout

```
newcomerguard/
├── app.py                  # Streamlit dashboard (6 tabs, live demo)
├── config.py               # all constants: windows, splits, weights
├── common.py               # JSON + Parquet/Pickle helpers
├── mentors.py              # mentor candidate index and scoring
├── topic_inference.py      # free-text → tags (MiniLM + cached embeddings)
├── s1_prepare.py           # XML → newcomers, events, churn labels
├── s2_graph.py             # network + SNA features + graph.gexf
├── s3_train.py             # churn models, ROC/PR, SHAP, ablation
├── s3b_graphsage.py        # optional GraphSAGE (GPU recommended)
├── s4_mentors.py           # mentor evaluation on the test split
├── s4b_compare_minilm.py   # TF-IDF vs MiniLM mentor similarity
├── s5_finetune.py          # LoRA data build / train / sample
├── s6_agent.py             # the agent (template, Ollama, or HF backend)
├── s6_langgraph.py         # LangGraph orchestration variant
├── make_ppt.py             # builds the final slide deck
├── run_all.sh              # CPU pipeline in order
├── data/
│   ├── raw/                # (not committed) Stack Exchange XML dumps
│   └── work/               # processed Parquet/JSONL (committed for demo)
├── outputs/                # metrics, figures, model, logs, PPT
├── tools/make_demo_data.py # fake XML for a 5-minute smoke test
├── COLAB_TRAINING.md       # GPU workflow (Colab)
└── requirements*.txt
```

## Quick start (uses the included processed data)

No download is needed for the dashboard: the processed `data/work/*.parquet`
and `outputs/` are in the repo.

```bash
git clone https://github.com/jathin-vamsi/newcomerguard.git
cd newcomerguard

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py               # open the URL it prints
```

The dashboard walks through all six steps, including a sixth tab where you can
type a brand-new Data Science question and watch topic detection + mentor
matching run (this tab downloads `all-MiniLM-L6-v2` on first use).

Check your machine before running anything heavy:

```bash
python ../check_env.py
```

## Reproduce from the raw data

1. Download a **small** site dump (do **not** use Stack Overflow) from
   <https://archive.org/details/stackexchange>, e.g.
   `datascience.stackexchange.com.7z` (~86 MB).
2. Extract it into `data/raw/datascience.stackexchange.com/`:

```bash
7z x datascience.stackexchange.com.7z -odata/raw/datascience.stackexchange.com
ls data/raw/datascience.stackexchange.com   # Posts.xml Comments.xml Users.xml ...
```

3. Run the CPU pipeline:

```bash
python s1_prepare.py --raw data/raw
python s2_graph.py
python s3_train.py
python s4_mentors.py
python s6_agent.py --split test --n 100 --llm none   # template writer
python make_ppt.py
```

Or run steps 1–4 and 6 in one shot:

```bash
bash run_all.sh
```

**Sanity checks**

- Step 1: `n_newcomers` > 1,000 and `churn_rate` between 0.2 and 0.9
  (Q&A sites run high; this dataset is ~0.91).
- Step 3: network-feature AUC clearly above 0.5 (here 0.686).
- Step 4: `hit@10` much higher than `random_hit@10`.

### 5-minute dry run with fake data

```bash
python tools/make_demo_data.py     # writes fake XML in the real format
bash run_all.sh
streamlit run app.py
```

The numbers are meaningless; it only proves the pipeline runs. Delete
`data/work/`, `outputs/`, and the fake `data/raw/*.xml` afterwards.

## Heavy ML: GraphSAGE and LoRA

```bash
pip install -r requirements-gpu.txt

python s3b_graphsage.py --epochs 200            # CPU works too, GPU is faster

python s5_finetune.py build-data                # 437 train / 116 val pairs
python s5_finetune.py train --model Qwen/Qwen2.5-1.5B-Instruct --epochs 1   # smoke test
python s5_finetune.py train --model Qwen/Qwen2.5-7B-Instruct --epochs 2     # 16 GB+ GPU
python s5_finetune.py sample --model Qwen/Qwen2.5-7B-Instruct               # compare with real replies
```

Run the agent with the adapter (or with a base model via Ollama):

```bash
python s6_agent.py --split test --n 100 \
  --llm hf --model Qwen/Qwen2.5-7B-Instruct --adapter outputs/lora_adapter

# No GPU / no adapter:
ollama pull qwen2.5:7b
python s6_agent.py --llm ollama --model qwen2.5:7b
```

A free Colab T4 is enough for the 1.5B smoke test; use an L4/A100 for 7B.
See **[COLAB_TRAINING.md](COLAB_TRAINING.md)** for the step-by-step upload /
train / download workflow.

> The LoRA adapter itself is not committed (large). Rebuild it with the
> commands above, or bring back `outputs/lora_adapter/` from Colab.

## Configuration

Everything lives in [`config.py`](config.py):

| Constant | Value | Meaning |
|---|---|---|
| `OBS_DAYS` | 14 | observation window for each newcomer |
| `CHURN_FROM, CHURN_TO` | 14, 44 | churn = no activity in days 14–44 |
| `SNAP_DAYS` | 7 | network snapshot interval (inside the 14-day window) |
| `WARMUP_DAYS` | 90 | skip the first 90 days of the community |
| `TOP_K` | 3 | mentors suggested per newcomer |
| `MENTOR_W` | `topic=.45, act=.40, speed=.10, load=.10, recip=.05` | mentor score weights |

## Data and licensing

- **Code:** MIT (see [LICENSE](../LICENSE)).
- **Data:** Stack Exchange data dumps are published under
  [CC BY-SA 4.0](https://archive.org/details/stackexchange). The processed
  tables in `data/work/` are derived from that dump and keep the same license.
- Raw XML dumps are **not** committed (too large); download them from the link
  above.
- All user identifiers are numeric Stack Exchange IDs; no private data is used.

## Limitations (also stated in the report)

- Observational, single-site data: associations, not causal effects.
- Churn is a proxy (inactivity), not a declared "leave" event.
- The mentor evaluation measures ranking of the person who actually replied;
  the retention estimate is underpowered (CI 0.58–1.74).
- Generated messages are **drafts** for a human mentor to review; a rule-based
  safety check blocks links, over-promising, and unfriendly text.
- The LoRA set is small (437 pairs), so treat the fine-tune as a demo.

## Acknowledgements

Data: Stack Exchange, Inc. (CC BY-SA 4.0). Graph analysis: NetworkX,
python-louvain. Models: scikit-learn, XGBoost, PyTorch Geometric,
Hugging Face Transformers/PEFT.
