import json
from pathlib import Path
import pandas as pd
from config import *

def ensure():
    for d in (RAW, WORK, OUT, FIG):
        d.mkdir(parents=True, exist_ok=True)

def save_json(name, obj):
    ensure()
    p = OUT / name
    old = json.loads(p.read_text()) if p.exists() else {}
    if isinstance(obj, dict) and isinstance(old, dict) and name == "metrics.json":
        old.update(obj); obj = old
    p.write_text(json.dumps(obj, indent=2, default=float))

def load_json(name, default=None):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else default

def read(name):
    p = WORK / name
    try:
        return pd.read_pickle(p)
    except Exception:
        q = WORK / Path(name).with_suffix(".parquet")
        if q.exists():
            return pd.read_parquet(q)
        raise

def write(df, name):
    ensure(); df.to_pickle(WORK / name)
    try:
        df.to_parquet(WORK / Path(name).with_suffix(".parquet"), index=False)
    except Exception:
        pass

SYSTEM = ("You help community mentors write a short, friendly first reply to a newcomer. Be warm, mention their topic, "
          "ask ONE clarifying question and invite them to keep participating. Max 60 words. No links, no promises.")

def user_prompt(who, title, tags, text, mentor):
    return f"Newcomer: {who}\nTitle: {title}\nTags: {tags}\nQuestion: {str(text)[:400]}\nSuggested mentor: @{mentor}\nWrite the first reply."
