"""Close the loop between ranked candidates, shopper confirmation and checkout."""

import json
from pathlib import Path

from policy import decide


def exercise(checkout, set_offer, merchant, payments):
    root = Path(__file__).resolve().parent
    catalog = json.loads((root / "evaluation.json").read_text())["catalog"]
    rows = json.loads((root / "adaptation.json").read_text())["queries"]
    # Scenario fixtures supply shopper confirmation independently of the ranking.
    cases = [
        (6, "prod_7", 4500, 7, False, False, "revalidate"),
        (19, "prod_10", 6500, 3, True, False, "revalidate"),
        (19, "prod_10", 6500, 3, False, False, "ask about budget"),
        (6, "prod_7", 4500, 7, False, True, "ask about substitution"),
        (6, "prod_7", 4500, 2, False, False, "ask about deadline"),
        (15, "prod_16", 12000, 7, False, False, "confirm product"),
        (6, None, 4500, 7, False, False, "confirm product"),
    ]
    output = []
    for i, confirmed, cap, days, sale, empty, want in cases:
        row = rows[i]
        offer = "DISCOUNT_15_PCT" if sale else "NO_PROMO"
        plan = decide(
            row["base"],
            catalog,
            confirmed=confirmed,
            cap=cap,
            days=days,
            unavailable=[confirmed] if empty else [],
            offer=offer,
        )
        if plan["decision"] != want:
            raise AssertionError((row["query"], plan, want))
        item = dict(
            query=row["query"],
            top=row["base"][0],
            confirmed=confirmed,
            budget=cap,
            days=days,
            offer=offer,
            stockout=empty,
            plan=plan,
        )
        if want == "revalidate":
            set_offer(confirmed, offer)
            order = checkout(
                merchant,
                payments,
                cap,
                confirmed,
                expected_quote=(plan["option"], plan["amount"]),
            )
            if (
                order["status"] != "completed"
                or order["product"] != catalog[confirmed]["name"]
            ):
                raise AssertionError("Checkout did not match confirmed item")
            item["receipt"] = order
        output.append(item)
    # A stale promotional quote remains affordable, but was never authorized at the higher price.
    set_offer("prod_10", "NO_PROMO")
    expected = catalog["prod_10"]["DISCOUNT_15_PCT"][1]
    from unittest.mock import patch

    with patch.object(
        payments, "post", side_effect=AssertionError("Unexpected token request")
    ) as send:
        try:
            checkout(
                merchant,
                payments,
                8000,
                "prod_10",
                expected_quote=(expected["option"], expected["amount"]),
            )
        except ValueError as exc:
            if str(exc) != "Reprice required before delegation":
                raise
        else:
            raise AssertionError("Stale quote accepted")
        send.assert_not_called()
    output.append(
        {
            "decision": "reconfirm price",
            "sku": "prod_10",
            "approved": expected["amount"],
            "current": catalog["prod_10"]["NO_PROMO"][1]["amount"],
            "budget": 8000,
            "delegation_calls": send.call_count,
        }
    )
    (root / "missions.json").write_text(json.dumps(output, indent=2) + "\n")
    print("8 mission checks passed")
