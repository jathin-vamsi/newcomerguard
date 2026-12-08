"""Checks what you already have for NewcomerGuard. Run:  python check_env.py   (from anywhere)"""
import importlib, os, shutil, subprocess, sys, time
from pathlib import Path

PKGS = [("pandas", "pandas"), ("numpy", "numpy"), ("scipy", "scipy"), ("sklearn", "scikit-learn"), ("xgboost", "xgboost"),
        ("networkx", "networkx"), ("matplotlib", "matplotlib"), ("statsmodels", "statsmodels"), ("streamlit", "streamlit"),
        ("pptx", "python-pptx"), ("PIL", "pillow"), ("requests", "requests"),
        ("torch", "torch"), ("torch_geometric", "torch_geometric"), ("transformers", "transformers"), ("peft", "peft"),
        ("accelerate", "accelerate"), ("bitsandbytes", "bitsandbytes")]
CORE = 12  # first 12 are needed for the CPU pipeline; the rest are for GraphSAGE / fine-tuning

print(f"Python {sys.version.split()[0]} (need 3.9+)\n\n== Python packages ==")
missing = []
for i, (mod, pip) in enumerate(PKGS):
    try:
        m = importlib.import_module(mod); print(f"  OK       {pip:16s} {getattr(m, '__version__', '')}")
    except ImportError:
        print(f"  MISSING  {pip:16s} {'(needed now)' if i < CORE else '(needed later: GraphSAGE / fine-tuning)'}"); missing.append((pip, i < CORE))
    except Exception as e:
        print(f"  ERROR    {pip:16s} installed but fails to import: {str(e)[:70]}")

print("\n== GPU ==")
try:
    import torch
    print("  torch sees GPU:", torch.cuda.is_available(), (torch.cuda.get_device_name(0) + f", {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB") if torch.cuda.is_available() else "")
except Exception:
    print("  torch not importable;", "nvidia-smi found" if shutil.which("nvidia-smi") else "no NVIDIA GPU tool found")

print("\n== Tools ==")
print("  7-Zip (to extract the dataset):", "OK" if any(shutil.which(x) for x in ("7z", "7za", "7zr")) else "MISSING (install 7-Zip)")
print("  Ollama:", "OK" if shutil.which("ollama") else "not installed (optional)")
print(f"  Free disk here: {shutil.disk_usage('.').free / 1e9:.0f} GB (a 7B model needs ~15 GB, 4-bit ~5 GB)")

print("\n== 7B-class models already on this laptop ==")
found = []
if shutil.which("ollama"):
    try:
        out = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=15).stdout
        for l in out.splitlines()[1:]: found.append(("ollama", l.split()[0]))
    except Exception: pass
hf = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub")
if hf.exists():
    for d in hf.glob("models--*"): found.append(("huggingface cache", d.name[8:].replace("--", "/")))
t0 = time.time(); skip = {"node_modules", ".git", "site-packages", "Windows", "Program Files", "AppData"}
for root in [Path.home() / x for x in ("models", "Downloads", "Documents", "Desktop", ".cache/lm-studio", "llama.cpp")] + [Path.cwd()]:
    if not root.exists(): continue
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in skip and dp.count(os.sep) - str(root).count(os.sep) < 4]
        for f in fn:
            if f.endswith(".gguf") or (f == "config.json" and any(x.endswith(".safetensors") for x in fn)):
                found.append(("local file", str(Path(dp) / (f if f.endswith(".gguf") else ""))))
        if time.time() - t0 > 25: break
if not found: print("  none found (you will download Qwen2.5-7B-Instruct, ~15 GB, or use Ollama)")
for kind, name in sorted(set(found)):
    tag = "   <-- 7B/8B" if any(k in name.lower() for k in ("7b", "8b", "7-b")) else ""
    print(f"  [{kind}] {name}{tag}")

print("\n== Summary ==")
need = [p for p, core in missing if core]; later = [p for p, core in missing if not core]
print("  Install now   :", ("pip install " + " ".join(need)) if need else "nothing, the CPU pipeline is ready")
print("  Install later :", ("pip install " + " ".join(later)) if later else "nothing")
print("  Tip: do NOT reinstall torch if it already works. Tell me the output and I will confirm what is left.")
