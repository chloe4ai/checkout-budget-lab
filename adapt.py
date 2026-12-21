"""Fit the final scoring layer on synthetic catalog pairs and audit query-level changes."""

import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import BertForSequenceClassification

root = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from search import bm25  # noqa: E402
from src.data.product_catalog import PRODUCTS  # noqa: E402

torch.manual_seed(7)
torch.set_num_threads(3)
folder = Path(sys.argv[2]) / "reranker"
model = BertForSequenceClassification.from_pretrained(
    folder, local_files_only=True
).eval()
model.requires_grad_(False)
tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
tokenizer.enable_padding()
tokenizer.enable_truncation(max_length=256)
catalog = {p["id"]: p for p in PRODUCTS}
docs = {
    key: " ".join([p["name"], *p["attributes"], p["description"]])
    for key, p in catalog.items()
}


@torch.no_grad()
def encode(pairs):
    chunks = []
    for start in range(0, len(pairs), 12):
        batch = tokenizer.encode_batch(pairs[start : start + 12])
        inputs = {
            k: torch.tensor([getattr(x, f) for x in batch])
            for k, f in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        }
        chunks.append(model.bert(**inputs).pooler_output)
    return torch.cat(chunks)


report = json.loads((root / "evaluation.json").read_text())
examples = []
for key, p in catalog.items():
    for q in [
        p["name"],
        " ".join(p["attributes"][:3]),
        " ".join(p["attributes"][3:6]) + " " + p["subcategory"],
    ]:
        assert q.lower() not in [r["query"].lower() for r in report["queries"]]
        order = bm25(list(docs.values()), [q])[0].argsort()[::-1]
        negatives = [list(docs)[i] for i in order if list(docs)[i] != key][:3]
        examples.append((q, [key, *negatives]))
x = encode([(q, docs[k]) for q, keys in examples for k in keys]).view(
    len(examples), 4, -1
)
queries = report["queries"]
groups = [
    list(
        dict.fromkeys(
            r["results"]["Fusion"]["candidates"]
            + r["results"]["MiniLM"]["top3"]
            + r["results"]["BM25"]["top3"]
        )
    )
    for r in queries
]
test = encode(
    [(r["query"], docs[key]) for r, g in zip(queries, groups, strict=True) for key in g]
)
head = model.classifier
head.weight.requires_grad_(True)
initial = head.weight.detach().clone()


def rankings():
    scores = head(test).detach().flatten().split([len(g) for g in groups])
    return [
        [group[i] for i in s.argsort(descending=True)]
        for s, group in zip(scores, groups, strict=True)
    ]


def loss():
    return torch.nn.functional.cross_entropy(
        head(x).squeeze(-1), torch.zeros(len(examples), dtype=torch.long)
    )


before = rankings()
start = loss().item()
opt = torch.optim.Adam([head.weight], lr=0.002)
for _ in range(50):
    opt.zero_grad()
    loss().backward()
    opt.step()
after = rankings()
rows = []
for r, base, tuned in zip(queries, before, after, strict=True):
    reduced = [sku for sku in base if sku in r["results"]["Fusion"]["candidates"]]
    assert len(reduced) == 5
    rows.append(
        {
            "query": r["query"],
            "label": r["label"],
            "shortlist": reduced,
            "base": base,
            "tuned": tuned,
        }
    )


def score(method):
    ranks = [
        r[method].index(r["label"]) + 1 if r["label"] in r[method] else None
        for r in rows
    ]
    return {
        "first": ranks.count(1),
        "top3": sum(x is not None and x <= 3 for x in ranks),
        "mrr": round(sum(1 / x for x in ranks if x) / len(rows), 3),
    }


stats = dict(
    training_groups=len(examples),
    loss_before=start,
    loss_after=loss().item(),
    weight_change=(head.weight - initial).norm().item(),
    shortlist=score("shortlist"),
    base=score("base"),
    tuned=score("tuned"),
)
assert stats["weight_change"] > 0 and stats["loss_after"] < start
print(stats)
(root / "adaptation.json").write_text(
    json.dumps({"metrics": stats, "queries": rows}, indent=2) + "\n"
)
