"""STEP 5: fine-tune the 7B model with LoRA so it writes first replies in the style of replies that kept newcomers.
   python s5_finetune.py build-data
   python s5_finetune.py train --model Qwen/Qwen2.5-1.5B-Instruct --epochs 1      (quick test)
   python s5_finetune.py train --model Qwen/Qwen2.5-7B-Instruct --epochs 2         (real run, GPU 16GB+, 4-bit QLoRA)
   python s5_finetune.py sample"""
import re, json, argparse, numpy as np, pandas as pd
from config import *
from common import *

def build_data():
    F, ev = read("features_scored.pkl"), read("events.pkl"); names = read("users.pkl").set_index("Id").DisplayName.to_dict()
    L = F[F.split.isin(["train", "val"]) & (F.churn == 0)]            # only newcomers who STAYED; never touches the test split
    rep = ev[(ev.kind != "question") & ev.is_edge].copy(); rep["target"] = rep.target.astype(int)
    rep = rep.merge(L[["user", "q_root", "W"]].rename(columns={"user": "target"}), on="target")
    rep = rep[(rep.root == rep.q_root) & (rep.time <= rep.W)].sort_values("time").drop_duplicates("target")
    rep = rep[rep.text.str.split().str.len().between(8, 70) & ~rep.text.str.contains(r"https?://|www\.")]
    d = rep.merge(L[["user", "title", "tags", "text", "split"]].rename(columns={"user": "target", "text": "qtext"}), on="target")
    for s, fn in [("train", "sft_train.jsonl"), ("val", "sft_val.jsonl")]:
        with open(WORK / fn, "w") as f:
            for r in d[d.split == s].itertuples():
                msgs = [dict(role="system", content=SYSTEM),
                        dict(role="user", content=user_prompt(names.get(r.target, "there"), r.title, r.tags, r.qtext, names.get(r.user, "a mentor"))),
                        dict(role="assistant", content=r.text)]
                f.write(json.dumps(dict(messages=msgs)) + "\n")
    s = dict(n_train=int((d.split == "train").sum()), n_val=int((d.split == "val").sum())); save_json("sft_summary.json", s); print(s)

def tok_example(tok, msgs, max_len):
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False)["input_ids"]; f = tok(prompt + msgs[-1]["content"] + tok.eos_token, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
    return dict(input_ids=f, attention_mask=[1] * len(f), labels=([-100] * len(p) + f[len(p):])[:len(f)])

def train(model_name, epochs, max_len, bs, ga):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments, DataCollatorForSeq2Seq
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cuda = torch.cuda.is_available(); bf16 = cuda and torch.cuda.is_bf16_supported()
    tok = AutoTokenizer.from_pretrained(model_name); tok.pad_token = tok.pad_token or tok.eos_token
    kw = {}
    if cuda:
        kw = dict(device_map="auto", quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                  bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16))
    model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
    if cuda: model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    load = lambda fn: [tok_example(tok, json.loads(l)["messages"], max_len) for l in open(WORK / fn)]
    tr, va = load("sft_train.jsonl"), load("sft_val.jsonl")
    args = TrainingArguments(output_dir=str(OUT / "lora_runs"), per_device_train_batch_size=bs, per_device_eval_batch_size=bs, gradient_accumulation_steps=ga,
                             num_train_epochs=epochs, learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.03, logging_steps=10, save_strategy="no",
                             report_to="none", bf16=bf16, fp16=(cuda and not bf16), remove_unused_columns=False, optim="paged_adamw_8bit" if cuda else "adamw_torch")
    tr_ = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=va, data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    base = tr_.evaluate()["eval_loss"]; tr_.train(); tuned = tr_.evaluate()["eval_loss"]
    model.save_pretrained(str(OUT / "lora_adapter")); tok.save_pretrained(str(OUT / "lora_adapter"))
    save_json("metrics.json", dict(llm=dict(model=model_name, epochs=epochs, n_train=len(tr), n_val=len(va), base_val_loss=base, tuned_val_loss=tuned,
                                            base_ppl=float(np.exp(base)), tuned_ppl=float(np.exp(tuned)))))
    h = [x for x in tr_.state.log_history if "loss" in x]
    plt.figure(figsize=(5.5, 4)); plt.plot([x["step"] for x in h], [x["loss"] for x in h], color="#0f9d8a", lw=2, label="training loss")
    plt.axhline(base, ls="--", color="#9aa5b1", label=f"base model val loss {base:.2f}"); plt.axhline(tuned, ls="--", color="#14213d", label=f"tuned val loss {tuned:.2f}")
    plt.xlabel("step"); plt.ylabel("loss"); plt.legend(fontsize=8); plt.title("LoRA fine-tuning"); plt.tight_layout(); plt.savefig(FIG / "llm_loss.png", dpi=160)
    print(f"validation loss: base {base:.3f} -> tuned {tuned:.3f}")

def sample(model_name, n=5):
    from s6_agent import LLM
    llm = LLM("hf", model_name, str(OUT / "lora_adapter"))
    for l in list(open(WORK / "sft_val.jsonl"))[:n]:
        m = json.loads(l)["messages"]; print("\nPROMPT:", m[1]["content"][:200], "\nREAL REPLY:", m[2]["content"], "\nMODEL:", llm.chat(m[:2]))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build-data", "train", "sample"]); ap.add_argument("--model", default=BASE_LLM)
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--max-len", type=int, default=512); ap.add_argument("--bs", type=int, default=2); ap.add_argument("--ga", type=int, default=8)
    a = ap.parse_args(); ensure()
    {"build-data": build_data, "train": lambda: train(a.model, a.epochs, a.max_len, a.bs, a.ga), "sample": lambda: sample(a.model)}[a.cmd]()
