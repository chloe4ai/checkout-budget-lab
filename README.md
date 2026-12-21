# From a shopping request to a verified order

**A developer lab for NVIDIA Retail Agentic Commerce Blueprint and RecSys Examples** · Independent project · Runs locally on a CPU

> “Something to carry my phone and keys on a hot hike.”

The catalog has cargo shorts. Semantic search ranked them **first**, keyword search ranked them **last**, and combining the two lists put them **eighth**. A reranker looking at five items never saw the shorts. Before training a better ranker, I changed what it could see.

**[Try the interactive demo](https://chloe4ai.github.io/checkout-budget-lab/)** · [Download for offline use](https://github.com/chloe4ai/checkout-budget-lab/raw/refs/heads/main/index.html)

Select **Chilly evenings** and turn off the 15% offer. Watch how the same deadline and budget change the checkout decision. The demo replays recorded merchant quotes and cannot place an order.

| If you have… | Start here |
| --- | --- |
| 1 minute | [Two orders and a stopped payment request](#two-orders-and-a-stopped-payment-request) |
| 3 minutes | [Debug candidate interference in NVIDIA’s HSTU reference](#debugging-independent-candidates) |
| 5 minutes | [Compare retrieval, reranking and supervised adaptation](#what-improved-retrieval) |
| A Python environment | [Reproduce the experiments](#reproduce-the-experiments) |

## Two orders and a stopped payment request

Both recorded journeys use the expanded candidate pool, an **explicit simulated shopper confirmation**, fresh merchant quotes, a one-time sandbox token, checkout completion and an independent order readback. The shopper supplies a budget and delivery deadline separately from the search text.

| Request | Constraints | What the merchant returned | Decision |
| --- | --- | --- | --- |
| Carry a phone and keys on a hike | $45 · 7 business days | Cargo Shorts · $35 + $3.50 tax + $5.99 delivery | Standard · **$44.49** |
| A soft layer for chilly evenings | $65 · 3 business days | Lightweight Hoodie · $55 − $8.25 offer + $4.67 tax + $12.99 delivery | Express · **$64.41** |
| Same hoodie, offer expires | $80 · $64.41 previously approved | New express total **$73.49** | Cancel and request confirmation · **0 token requests** |

Why stop under budget? The shopper approved a specific quote. The remaining budget does not authorize a price increase. The test instruments the payment client so any attempt to delegate payment fails the test.

[Eight recorded scenarios](missions.json) · [Checkout client](run.py) · [Decision policy](policy.py) · [Earlier shipping-only baseline](CHECKOUT.md)

The 15% promotion is a controlled input to the Blueprint. The merchant computes the amounts. Stockout and consent are simulated fixtures. The merchant and payment applications run in-process with a temporary database. No live charges, customer data, shipping or post-purchase messages.

## Debugging independent candidates

**Symptom** · A developer batches two independent candidate items after a shopper’s history. Changing candidate A changes B’s representation even when the history and B stay fixed.

**Reproduction** · Run the PyTorch attention reference from NVIDIA’s [Hierarchical Sequential Transduction Unit (HSTU) example](https://github.com/NVIDIA/recsys-examples/blob/b0345f96ba356e24720faddec9aa87be40459764/examples/hstu/ops/pt_ops/pt_hstu_attention.py) on two histories of different lengths. Perturb only A’s value vector. Measure the largest absolute change in B’s output.

| Operator input | Trials with a change in B | Seed 0 · max change |
| --- | ---: | ---: |
| Omit target counts, ordinary causal attention | 32 / 32 | 1.73189 |
| Pass two targets per sequence, one candidate per group | 0 / 32 | 0.00000 |

**Fix for this layout** · Supply `num_targets=torch.tensor([2, 2])` with `target_group_size=1`. The count excludes the history. For candidates that should interact, review the grouping semantics before applying this fix. Ordinary causal attention is expected to mix earlier tokens.

**Check the fix** · B’s gradient with respect to A is zero. Its history gradient stays nonzero. Batched outputs agree with separate calls under the same sequence scaling. [Inspect all trials](attention.json) or [run the probe](hstu_probe.py).

This is a separate integration diagnostic. The probe uses the pinned reference mask and attention math, with local PyTorch packing and padding in place of two FBGEMM layout operations. It uses synthetic tensors. The shopping search pipeline below does not use HSTU. No full HSTU training, accelerator throughput or production recommendation lift was measured.

## What improved retrieval?

17 Blueprint products · 24 hand-written English requests · one intended item per request. All methods use the same catalog text.

| Method | Intended item first | In first three |
| --- | ---: | ---: |
| BM25 keyword scoring | 18 / 24 | 22 / 24 |
| MiniLM semantic search | 20 / 24 | 23 / 24 |
| Reciprocal rank fusion | 21 / 24 | 22 / 24 |
| Cross-encoder on the first five fused candidates | 21 / 24 | 22 / 24 |
| Same scorer, expanded candidate pool | **23 / 24** | **24 / 24** |
| Expanded pool after scoring-head fine-tuning | 23 / 24 | 24 / 24 |

**Change the inputs first.** Add the first three items from each retriever to the first five from fusion, then deduplicate. This costs 140 query–item pairs versus 120 across the sample. The two extra first-place matches were the cargo shorts and the hoodie. The controlled comparison filters the same frozen scores to each pool. [Query-level rankings](adaptation.json) · [Search and quote data](evaluation.json)

**Test whether training helps.** I generated 51 training groups from product names and attributes, each with one target and three hard negatives. I froze the encoder and updated 384 scoring weights for 50 steps. Training loss fell from 0.00730 to 0.00052. First-place matches stayed at 23. I would keep the frozen scorer for the next trial. [Training code](adapt.py)

**Inspect the miss.** “Formal shoes without laces” still put canvas sneakers above leather loafers. The simulated shopper confirms loafers, so the policy stops. A next experiment would collect preference pairs for explicit exclusions and compare against a structured attribute filter.

These are exploratory results on the same small catalog. The development queries informed the pool design. They are distinct from the synthetic training prompts and are not a blind benchmark. A retailer would need independent queries, multiple acceptable labels, latency measurements and a controlled online test before drawing conclusions about conversion. This is supervised cross-encoder head tuning. No Nemotron, NeMo RL, generative model post-training or live NVIDIA inference endpoint was used.

## Reproduce the experiments

Tested with Python 3.12 on Apple silicon. Use a new checkout next to this repository, with Git, curl and uv available. The example installs the lab dependencies in the new checkout’s virtual environment. The first run downloads the model artifacts and pinned reference file into a sibling cache.

```bash
git clone https://github.com/NVIDIA-AI-Blueprints/Retail-Agentic-Commerce.git ../retail-blueprint
git -C ../retail-blueprint checkout 83c5f221baa8ec95bf4104d62b076c43199a13cd
(cd ../retail-blueprint && uv sync --frozen --python 3.12)
uv pip install --python ../retail-blueprint/.venv/bin/python -r requirements.txt
bash reproduce.sh
```

Open `index.html` locally. Each run refreshes the result files. Sandbox order identifiers change. The baseline places two additional test orders in a separate temporary database. The full run checks 544 policy boundaries, 32 attention trials, 24 search requests, eight shopping scenarios and four receipt readbacks. [Regression checks](verify.py)

**Troubleshooting** · If the ranking results change, compare the pinned model files and query-level ranks before interpreting the totals. If the catalog changes, verify the Blueprint revision and recheck price fixtures. For an attention-only rerun after setup, use `../retail-blueprint/.venv/bin/python hstu_probe.py ../lab-assets/pt.py`.

**Sources** · [NVIDIA Retail Agentic Commerce](https://github.com/NVIDIA-AI-Blueprints/Retail-Agentic-Commerce/tree/83c5f221baa8ec95bf4104d62b076c43199a13cd) · [NVIDIA RecSys Examples](https://github.com/NVIDIA/recsys-examples/tree/b0345f96ba356e24720faddec9aa87be40459764) · [Sentence Transformers MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [MS MARCO cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2). Weights and upstream code are fetched separately with pinned revisions and file checksums.
