"""Fetch immutable public artifacts into a separate cache and verify before use."""

import hashlib
import subprocess
import sys
from pathlib import Path

dense = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
cross = "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/resolve/233902d25c440f23af6f7d6e94d2946bac0bee0a/"
reference = "https://raw.githubusercontent.com/NVIDIA/recsys-examples/b0345f96ba356e24720faddec9aa87be40459764/examples/hstu/ops/pt_ops/pt_hstu_attention.py"
assets = [
    (
        "pt.py",
        reference,
        "a0f2465b046c016f8db0af0c7d19a5be1c0c5a20300c1209acd63e8141654aca",
    ),
    (
        "tokenizer.json",
        dense + "tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    ),
    (
        "model.onnx",
        dense + "onnx/model.onnx",
        "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    ),
    (
        "reranker/tokenizer.json",
        cross + "tokenizer.json",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    (
        "reranker/model.onnx",
        cross + "onnx/model.onnx",
        "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
    ),
    (
        "reranker/model.safetensors",
        cross + "model.safetensors",
        "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae",
    ),
    (
        "reranker/config.json",
        cross + "config.json",
        "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc",
    ),
]
for name, url, checksum in assets:
    path = Path(sys.argv[1]) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        subprocess.run(
            ["curl", "--retry", "3", "-fsSL", url, "-o", str(path)], check=True
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Remove invalid cached asset and retry: {name}")
print("Verified 7 pinned artifacts")
