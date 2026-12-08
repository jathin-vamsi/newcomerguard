# Google Colab: GraphSAGE + LoRA fine-tuning

The CPU pipeline (steps 1-4) is already done locally on `datascience.stackexchange.com`.
Use Colab only for the two GPU steps:

- `s3b_graphsage.py` - optional GraphSAGE churn model
- `s5_finetune.py` - LoRA fine-tune of Qwen2.5

## 0. Upload

The bundle is at:

```
~/Documents/social_technical/newcomerguard_colab.zip
```

It contains the code, `data/work/*.parquet`, and `outputs/`. It does **not** contain
`data/raw` or the local `.pkl` files. `common.read()` automatically falls back to
Parquet, so Colab does not need to match your local pandas version.

Upload the zip to Google Drive (`MyDrive`).

## 1. Colab cell 1 - unzip and check the GPU

```python
from google.colab import drive
drive.mount('/content/drive')
!cp /content/drive/MyDrive/newcomerguard_colab.zip /content/
!unzip -q /content/newcomerguard_colab.zip -d /content/
%cd /content/newcomerguard
!nvidia-smi
```

## 2. Colab cell 2 - check the data

```python
import pandas as pd, json
import common
print("pandas", pd.__version__)
print(common.read("features_scored.pkl").shape)          # (19549, 31)
print(list(json.load(open("outputs/metrics.json"))["churn"]))
```

If this prints the shape and the model names, you are ready.

## 3. GraphSAGE (optional, a few minutes on GPU)

```python
!pip install -q torch_geometric
!python s3b_graphsage.py --epochs 200
```

It updates `outputs/metrics.json` (adds `GraphSAGE`), `data/work/test_preds.pkl` /
`.parquet`, and writes `outputs/figures/roc_all_models.png`.

## 4. LoRA fine-tuning

```python
!pip install -q transformers peft accelerate bitsandbytes
!python s5_finetune.py build-data
```

`build-data` is fast and prints `{'n_train': 437, 'n_val': 116}`. It uses only
train/val newcomers and never the test split.

Quick smoke test with the 1.5B model (~3 GB download):

```python
!python s5_finetune.py train --model Qwen/Qwen2.5-1.5B-Instruct --epochs 1
```

Real run with the 7B model (~15 GB download; needs an L4/A100, or 4-bit on a T4):

```python
!python s5_finetune.py train --model Qwen/Qwen2.5-7B-Instruct --epochs 2
```

If the 7B run runs out of memory:

```python
!python s5_finetune.py train --model Qwen/Qwen2.5-7B-Instruct --epochs 2 --bs 1 --ga 16
```

It writes `outputs/lora_adapter/`, adds `llm` to `outputs/metrics.json`, and writes
`outputs/figures/llm_loss.png`.

## 5. Optional - run the agent with the fine-tuned model

This needs a GPU with enough VRAM for the base model (the agent loads it in fp16,
not 4-bit; a 7B model needs more than 16 GB).

```python
!python s6_agent.py --split test --n 100 --llm hf --model Qwen/Qwen2.5-7B-Instruct --adapter outputs/lora_adapter
```

On a free T4, use the 1.5B model/adapter instead, or skip this and run the agent
locally with the template writer (`--llm none`).

It writes `outputs/agent_log.jsonl` and `outputs/agent_summary.json`.

## 6. Download the results

```python
import os, zipfile
files = [
    "outputs/metrics.json",
    "outputs/figures/llm_loss.png",
    "outputs/figures/roc_all_models.png",
    "outputs/agent_log.jsonl",
    "outputs/agent_summary.json",
    "outputs/sft_summary.json",
    "data/work/test_preds.pkl",
    "data/work/test_preds.parquet",
]
for root, _, fs in os.walk("outputs/lora_adapter"):
    for f in fs:
        files.append(os.path.join(root, f))
with zipfile.ZipFile("/content/drive/MyDrive/newcomerguard_results.zip", "w") as z:
    for f in files:
        if os.path.exists(f):
            z.write(f)
print("saved newcomerguard_results.zip")
```

Download `newcomerguard_results.zip` from Drive.

## 7. Put the results back locally

```bash
cd ~/Documents/social_technical/newcomerguard
unzip -o ~/Downloads/newcomerguard_results.zip -d .
.venv/bin/python make_ppt.py
.venv/bin/python -m streamlit run app.py
```

Because the uploaded bundle already contains the local `outputs/metrics.json`,
`save_json()` merges the new `GraphSAGE` / `llm` keys into it. If you used a fresh
Colab without that file, merge instead of overwriting:

```python
import json
local = json.load(open("outputs/metrics.json"))
colab = json.load(open("/path/to/colab/metrics.json"))
local.update(colab)
json.dump(local, open("outputs/metrics.json", "w"), indent=2)
```

## Notes

- The 7B download is ~15 GB. A free T4 has ~16 GB VRAM; 4-bit QLoRA fits but is
  slow. An L4/A100 is safer.
- There are only **437 training pairs**, so the LoRA run is a small demo. The
  validation loss may not improve much; report the real number.
- The churn threshold currently saved in `outputs/model_meta.json` is F1-optimal
  and flags ~99.7% of test users. Before the agent demo, use a budget-based rule
  (e.g. top 20% by risk) or calibrate the model.
- The agent's `hf` backend uses `torch_dtype` (deprecated in transformers 5, still
  works with a warning). `peft`, `accelerate`, and `bitsandbytes` are required.
