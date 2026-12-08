# NewcomerGuard

**Predict which newcomers are about to leave an online community, match them with the best mentor from the social network, and let an AI agent draft a friendly welcome.**

Built and evaluated end-to-end on the public **datascience.stackexchange.com** data dump (2014-05-13 → 2024-03-31).

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/code%20license-MIT-green.svg)](LICENSE)
[![Data: CC BY-SA 4.0](https://img.shields.io/badge/data-CC%20BY--SA%204.0-lightgrey.svg)](https://archive.org/details/stackexchange)

<p align="center">
  <img src="newcomerguard/outputs/figures/network.png" alt="Interaction network" width="48%">
  <img src="newcomerguard/outputs/figures/roc_all_models.png" alt="ROC curves" width="48%">
</p>

---

## Repository layout

This repository is the **whole project in one place**:

```
social_technical/
├── README.md                  # this file
├── LICENSE                    # MIT (code)
├── check_env.py               # environment / GPU / package checker
└── newcomerguard/             # the project itself
    ├── app.py                 # Streamlit dashboard (6 tabs)
    ├── s1_prepare.py ... s6_agent.py
    ├── config.py, common.py, mentors.py, topic_inference.py
    ├── data/work/             # processed Parquet tables (committed)
    ├── outputs/               # metrics, figures, model, agent logs
    ├── tools/make_demo_data.py
    ├── COLAB_TRAINING.md      # GPU workflow for GraphSAGE + LoRA
    ├── requirements.txt
    └── requirements-gpu.txt
```

**All commands below are run from `newcomerguard/`.**

## Results (real data)

**Dataset:** 29,308 users · 159,318 events · **19,549 newcomers** · 90.8% churn ·
11,650 train / 3,883 val / 3,884 test / 132 live.

**Interaction graph:** 26,823 nodes · 71,822 edges · 508 communities ·
modularity 0.534 · average degree 4.44.

| Churn model (test, n = 3,884) | AUC | PR-AUC | F1 |
|---|---:|---:|---:|
| Logistic Regression (all features) | 0.664 | 0.957 | 0.967 |
| XGBoost (activity only) | 0.657 | 0.954 | 0.967 |
| **XGBoost + network features** | **0.686** | **0.961** | **0.967** |
| GraphSAGE | 0.675 | 0.962 | 0.967 |

| Mentor matching (test, n = 1,500) | NewcomerGuard | Random |
|---|---:|---:|
| hit@1 | **13.8%** | 0.3% |
| hit@3 | **24.9%** | 1.0% |
| hit@10 | **42.8%** | 3.3% |

Network features add **+0.029 AUC** over activity-only XGBoost and account for
about **33% of mean absolute SHAP importance**. Mentor coverage is **79.9%**;
the retention odds ratio is **1.00 (95% CI 0.58–1.74)**, i.e. no significant
retention effect in this observational data — the report states this honestly.

## Quick start

The processed data and trained model are committed, so the dashboard runs
without downloading the raw dump.

```bash
git clone https://github.com/jathin-vamsi/newcomerguard.git
cd newcomerguard/newcomerguard      # repo root -> project folder
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Check your environment first (optional):

```bash
python ../check_env.py
```

## Reproduce the full pipeline

1. Download a small dump from
   <https://archive.org/details/stackexchange>, e.g.
   `datascience.stackexchange.com.7z`.
2. Extract into `newcomerguard/data/raw/datascience.stackexchange.com/`.
3. From `newcomerguard/`:

```bash
python s1_prepare.py --raw data/raw
python s2_graph.py
python s3_train.py
python s4_mentors.py
python s6_agent.py --split test --n 100 --llm none
python make_ppt.py
```

Or run steps 1–4 and 6 in one shot with `bash run_all.sh`.

Heavy GPU steps (GraphSAGE, Qwen LoRA) and the Google Colab workflow are
documented in **[newcomerguard/COLAB_TRAINING.md](newcomerguard/COLAB_TRAINING.md)**.

## Full documentation

The detailed README — pipeline diagram, configuration, mentor weights, agent
design, sanity checks, limitations, and licensing — is here:

**[newcomerguard/README.md](newcomerguard/README.md)**

## Data and licensing

- **Code:** MIT (see [LICENSE](LICENSE)).
- **Data:** Stack Exchange dumps are published under
  [CC BY-SA 4.0](https://archive.org/details/stackexchange). The processed
  tables in `newcomerguard/data/work/` are derived from that dump and keep the
  same license.
- Raw XML dumps (425 MB) are **not** committed; download them from the link
  above. The trained LoRA adapter is also not committed (it is rebuilt on a GPU).

## Honest limits

- Observational, single-site data: associations, not causal effects.
- Churn is a proxy (inactivity), not a declared "leave" event.
- The mentor-retention estimate is underpowered.
- Generated messages are drafts for a human mentor; a rule-based safety check
  blocks links, over-promising, and unfriendly text.
- The LoRA training set is small (437 pairs), so the fine-tune is a demo.
