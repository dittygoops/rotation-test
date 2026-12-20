import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_s1 import *
from huggingface_hub import snapshot_download, HfApi
lg = get_logger("s1_download")
for k, (repo, rev) in MODELS.items():
    p = snapshot_download(repo, revision=rev, allow_patterns=["*.safetensors", "*.json", "*.txt", "merges.txt"], cache_dir=f"{ROOT}/data/hf_cache/hub")
    lg.info(f"{repo}@{rev} -> {p}: {os.listdir(p)}")
info = HfApi().model_info(MINILM)
lg.info(f"minilm siblings: {[s.rfilename for s in info.siblings]}")
p = snapshot_download(MINILM, revision=info.sha, allow_patterns=["*.safetensors", "*.json", "*.txt"], cache_dir=f"{ROOT}/data/hf_cache/hub")
lg.info(f"{MINILM}@{info.sha} -> {p}: {os.listdir(p)}")
