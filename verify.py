"""Regression checks for a pinned demo. Run via reproduce.sh."""

import json
from pathlib import Path

from policy import decide


def read(name):
    return json.loads(Path(name + ".json").read_text())


if not __debug__:
    raise RuntimeError("Tests require Python assertions")
ev = read("evaluation")
ad = read("adaptation")
cat = ev["catalog"]
assert len(cat) == 17
assert len(ev["queries"]) == len(ad["queries"]) == 24
assert len(set(r["query"] for r in ad["queries"])) == 24
for x, y in zip(ev["queries"], ad["queries"], strict=True):
    assert x["query"] == y["query"] and x["label"] == y["label"]
    r = x["results"]
    assert set(y["shortlist"]) == set(r["Fusion"]["candidates"])
    assert (
        set(y["base"])
        == set(y["tuned"])
        == set(y["shortlist"] + r["BM25"]["top3"] + r["MiniLM"]["top3"])
    )
    assert all(k in cat for k in y["base"])
for method in ["shortlist", "base", "tuned"]:
    assert (
        sum(row[method][0] == row["label"] for row in ad["queries"])
        == ad["metrics"][method]["first"]
    )
assert ad["metrics"]["weight_change"] > 0
assert [
    ad["metrics"][method]["first"] for method in ("shortlist", "base", "tuned")
] == [21, 23, 23]
probes = read("attention")
assert len(probes) == 32 and all(
    r["without_target_counts"] > 0
    and r["with_target_counts"] == 0
    and r["cross_gradient"] == 0
    and r["history_gradient"] > 0
    and r["batch_error"] < 1e-5
    for r in probes
)
checks = 0
for sku, item in cat.items():
    for offer in ("NO_PROMO", "DISCOUNT_15_PCT"):
        standard, express = item[offer]
        assert 0 < standard["amount"] < express["amount"]
        for limit in (
            standard["amount"] - 1,
            standard["amount"],
            express["amount"] - 1,
            express["amount"],
        ):
            for days in (2, 3, 6, 7):
                plan = decide(
                    [sku], cat, confirmed=sku, cap=limit, days=days, offer=offer
                )
                expected = (
                    express
                    if days >= 3 and limit >= express["amount"]
                    else standard
                    if days >= 7 and limit >= standard["amount"]
                    else None
                )
                if expected:
                    assert (
                        plan["option"] == expected["option"]
                        and plan["amount"] == expected["amount"]
                    )
                else:
                    assert plan["decision"] != "revalidate"
                checks += 1
missions = read("missions")
assert len(missions) == 8 and missions[-1]["delegation_calls"] == 0
assert [x["receipt"]["totals"]["total"] for x in missions if "receipt" in x] == [
    4449,
    6441,
]
receipts = read("orders") + [r["receipt"] for r in missions if "receipt" in r]
assert len({r["order"] for r in receipts}) == 4
for r in receipts:
    assert r["status"] == "completed" and r["totals"]["total"] <= r["budget"]
    assert r["trace"][-1] == ["GET", "/checkout_sessions/{id}", 200, "completed"]
    assert sum(t[1].endswith("/delegate_payment") for t in r["trace"]) == 1
assert read("blocked")["status"] == "canceled"
print(
    f"PASS {checks} quote boundaries, 32 attention trials, 24 searches, 8 scenarios and 4 receipt readbacks"
)
