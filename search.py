"""Compare lexical and dense retrieval. Labels are used only by the scorer."""

import math
import re
from collections import Counter

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

CASES = [
    ("a basic cotton crew neck for every day", 1),
    ("a slim undershirt that won't show at my neckline", 2),
    ("a top with bold printed artwork", 3),
    ("a luxury Pima shirt for the office", 4),
    ("indigo pants with five pockets", 5),
    ("smart casual trousers for work", 6),
    ("something to carry my phone and keys on a hot hike", 7),
    ("stretchy pants for yoga class", 8),
    ("a stonewashed trucker for fall", 9),
    ("something cozy with a zipper and a hood", 10),
    ("a wind resistant nylon jacket", 11),
    ("something woven to hold up my pants", 12),
    ("cut glare when I'm driving in the sun", 13),
    ("adjustable headwear for the ballpark", 14),
    ("white low tops for a city walk", 15),
    ("formal shoes without laces", 16),
    ("cushioned footwear for a ten mile run", 17),
    ("a plain regular fit t-shirt", 1),
    ("streetwear tee with a graphic", 3),
    ("a soft layer for chilly evenings", 10),
    ("protect my eyes from UV rays", 13),
    ("a snapback for sunny days", 14),
    ("leather slip ons for a wedding", 16),
    ("breathable mesh trainers", 17),
]


def bm25(docs, queries):
    def words(s):
        return Counter(re.findall(r"[a-z0-9]+", s.lower()))

    bags = list(map(words, docs))
    mean = sum(b.total() for b in bags) / len(bags)
    df = Counter(w for b in bags for w in b)

    def score(q, b):
        return sum(
            math.log(1 + (len(bags) - df[w] + 0.5) / (df[w] + 0.5))
            * b[w]
            * 2.5
            / (b[w] + 1.5 * (0.25 + 0.75 * b.total() / mean))
            for w in words(q)
        )

    return np.array([[score(q, b) for b in bags] for q in queries])


def embed(texts, folder, paired=False):
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.enable_padding()
    tok.enable_truncation(max_length=256)
    ort.disable_telemetry_events()
    model = ort.InferenceSession(
        str(folder / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    vectors = []
    for start in range(0, len(texts), 8):
        batch = tok.encode_batch(texts[start : start + 8])
        inputs = {
            k: np.array([getattr(x, field) for x in batch], dtype=np.int64)
            for k, field in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        }
        mask = inputs["attention_mask"][:, :, None]
        states = model.run(None, inputs)[0]
        if paired:
            vectors.extend(states.flatten())
            continue
        means = (states * mask).sum(1) / mask.sum(1)
        vectors.extend(means / np.linalg.norm(means, axis=1, keepdims=True))
    return np.array(vectors)


def evaluate(products, folder):
    docs = [" ".join([p["name"], *p["attributes"], p["description"]]) for p in products]
    queries = [q for q, _ in CASES]
    encoded = embed(docs + queries, folder)
    dense = encoded[len(docs) :] @ encoded[: len(docs)].T
    lexical = bm25(docs, queries)

    def ranks(x):
        return (
            np.argsort(np.argsort(-x, axis=1, kind="stable"), axis=1, kind="stable") + 1
        )

    hybrid = 1 / (60 + ranks(dense)) + 1 / (60 + ranks(lexical))
    candidates = np.argsort(-hybrid, axis=1, kind="stable")[:, :5]
    pairs = [(q, docs[j]) for q, group in zip(queries, candidates) for j in group]
    scores = embed(pairs, folder / "reranker", True).reshape(len(queries), 5)
    # Only re-order five candidates. Keep the rest in fusion order.
    rerank = -ranks(hybrid).astype(float)
    np.put_along_axis(rerank, candidates, 100 + scores, axis=1)
    rows = []
    for i, (q, target) in enumerate(CASES):
        row = {"query": q, "label": f"prod_{target}", "results": {}}
        for name, scores in [
            ("BM25", lexical),
            ("MiniLM", dense),
            ("Fusion", hybrid),
            ("Reranked", rerank),
        ]:
            ids = [products[j]["id"] for j in np.argsort(-scores[i], kind="stable")]
            row["results"][name] = {
                "rank": ids.index(row["label"]) + 1,
                "top3": ids[:3],
                "candidates": ids[:5],
            }
        rows.append(row)
    metrics = {}
    for name in rows[0]["results"]:
        pos = [r["results"][name]["rank"] for r in rows]
        metrics[name] = {
            "first": pos.count(1),
            "top3": sum(x <= 3 for x in pos),
            "mrr": round(sum(1 / x for x in pos) / len(pos), 3),
        }
    return {"metrics": metrics, "queries": rows}
