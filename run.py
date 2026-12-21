"""Exercise the NVIDIA demo merchant and payment applications in an isolated process."""

import json
import os
import secrets
import subprocess
import sys
import tempfile
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
BLUEPRINT = Path(sys.argv[1]).resolve()
REVISION = "83c5f221baa8ec95bf4104d62b076c43199a13cd"
if (
    subprocess.check_output(
        ["git", "-C", str(BLUEPRINT), "rev-parse", "HEAD"], text=True
    ).strip()
    != REVISION
):
    raise SystemExit("Use the Blueprint revision in README.md")
sys.path.insert(0, str(BLUEPRINT))
sandbox = tempfile.TemporaryDirectory()
missions_only = "--missions" in sys.argv
models = (
    Path(sys.argv[2]).resolve() if len(sys.argv) > 2 and not missions_only else None
)
os.chdir(sandbox.name)
os.environ.update(
    MERCHANT_API_KEY=secrets.token_hex(),
    PSP_API_KEY=secrets.token_hex(),
    DATABASE_URL="sqlite:///./lab.db",
    WEBHOOK_URL="http://127.0.0.1:1",
    POST_PURCHASE_AGENT_URL="http://127.0.0.1:1",
)

# Import only after isolating the database and environment.
# ruff: noqa: E402
from fastapi.testclient import TestClient
from src.merchant.main import app
from src.merchant.services.promotion import PromotionAction, PromotionDecisionOutput
from src.payment.main import app as payments


def client(app, key):
    return TestClient(app, headers={"Authorization": "Bearer " + os.environ[key]})


def check(condition, message):
    if not condition:
        raise ValueError(message)


def choose(quotes, cap):
    eligible = [q for q in quotes if q["amount"] <= cap]
    return min(eligible, key=lambda q: (q["latest"], q["amount"]), default=None)


def checkout(m, p, cap, sku="prod_1", preview=False, expected_quote=None):
    trace = []

    def call(service, path, data=None, expected=200):
        if data is None:
            response = service.get(path)
        else:
            response = service.post(
                path, json=data, headers={"Idempotency-Key": str(uuid.uuid4())}
            )
        check(
            response.status_code == expected, f"{path} returned {response.status_code}"
        )
        result = response.json()
        trace.append(
            [
                response.request.method,
                path.replace(result.get("id", "-"), "{id}")
                if path.startswith("/checkout")
                else path,
                expected,
                result.get("status", "delegated"),
            ]
        )
        return result

    cart = call(
        m,
        "/checkout_sessions",
        {
            "items": [{"id": sku, "quantity": 1}],
            "buyer": {"first_name": "Demo", "email": "demo@example.com"},
            "fulfillment_address": {
                "name": "Demo Shopper",
                "line_one": "100 Test St",
                "city": "Example",
                "state": "CA",
                "country": "US",
                "postal_code": "00000",
            },
        },
        201,
    )
    path = "/checkout_sessions/" + cart["id"]

    def quote(option):
        session = call(m, path, {"fulfillment_option_id": option})
        check(
            session["status"] == "ready_for_payment"
            and session["fulfillment_option_id"] == option
            and session["currency"] == "usd",
            "Unexpected quote",
        )
        return {t["type"]: t["amount"] for t in session["totals"]}

    quotes = []
    for opt in cart["fulfillment_options"]:
        totals = quote(opt["id"])
        quotes.append(
            {
                "option": opt["id"],
                "shipping": opt["title"],
                "eta": opt["subtitle"],
                "latest": opt["latest_delivery_time"],
                "amount": totals["total"],
                "fees": totals["fulfillment"],
            }
        )
    if preview:
        for q in quotes:
            del q["latest"]
        cancelled = call(m, path + "/cancel", {})
        check(cancelled["status"] == "canceled", "Preview remained open")
        return quotes
    selected = choose(quotes, cap)
    if not selected:
        cancelled = call(m, path + "/cancel", {})
        check(
            cancelled["status"] == "canceled" and not cancelled.get("order"),
            "Cancellation failed",
        )
        return {"budget": cap, "status": "canceled", "trace": trace}
    totals = quote(selected["option"])
    amount = totals["total"]
    check(
        amount == selected["amount"] and 0 < amount <= cap,
        "Quote changed or over budget",
    )
    check(
        totals["subtotal"] + totals["tax"] + totals["fulfillment"] == amount,
        "Total mismatch",
    )
    if expected_quote and (selected["option"], amount) != expected_quote:
        check(
            call(m, path + "/cancel", {})["status"] == "canceled", "Cancellation failed"
        )
        raise ValueError("Reprice required before delegation")
    expiry = datetime.now(UTC) + timedelta(minutes=10)
    token = call(
        p,
        "/agentic_commerce/delegate_payment",
        {
            "payment_method": {
                "type": "card",
                "card_number_type": "fpan",
                "virtual": False,
                "number": "4111111111111111",
                "exp_month": "12",
                "exp_year": str(expiry.year + 2),
                "display_card_funding_type": "credit",
                "display_last4": "1111",
            },
            "allowance": {
                "reason": "one_time",
                "max_amount": amount,
                "currency": "usd",
                "checkout_session_id": cart["id"],
                "merchant_id": "merchant_001",
                "expires_at": expiry.isoformat(),
            },
            "risk_signals": [{"type": "card_testing", "action": "authorized"}],
        },
        201,
    )
    check(token["id"].startswith("vt_"), "Missing sandbox token")
    done = call(
        m,
        path + "/complete",
        {
            "payment_data": {
                "token": token["id"],
                "provider": cart["payment_provider"]["provider"],
            }
        },
    )
    saved = call(m, path)
    check(
        saved["status"] == done["status"] == "completed"
        and saved["order"]["id"] == done["order"]["id"],
        "Order readback failed",
    )
    check(
        saved["fulfillment_option_id"] == selected["option"]
        and next(t["amount"] for t in saved["totals"] if t["type"] == "total")
        == amount,
        "Final quote mismatch",
    )
    for q in quotes:
        del q["latest"]
    return {
        "order": saved["order"]["id"],
        "product": cart["line_items"][0]["name"],
        "budget": cap,
        "quotes": quotes,
        "selected": selected["option"],
        "totals": totals,
        "status": saved["status"],
        "trace": trace,
    }


fixed = PromotionDecisionOutput(
    product_id="prod_1",
    action=PromotionAction.NO_PROMO.value,
    reason_codes=["NO_URGENCY"],
    reasoning="Fixed baseline",
)
with (
    patch(
        "src.merchant.services.promotion.PromotionAgentClient.get_promotion_decision",
        return_value=fixed,
    ) as promo,
    patch("src.merchant.protocols.acp.api.routes.checkout.trigger_post_purchase_flow"),
    client(app, "MERCHANT_API_KEY") as m,
    client(payments, "PSP_API_KEY") as p,
):

    def set_offer(sku, offer):
        promo.return_value = PromotionDecisionOutput(
            product_id=sku,
            action=offer,
            reason_codes=["HIGH_INVENTORY"] if offer != "NO_PROMO" else ["NO_URGENCY"],
            reasoning="Controlled test offer",
        )

    if missions_only:
        from missions import exercise

        exercise(checkout, set_offer, m, p)
        sys.exit(0)
    orders = [checkout(m, p, b) for b in (3500, 4100)]
    check(len({o["order"] for o in orders}) == 2, "Duplicate order")
    check(
        [o["selected"] for o in orders] == ["shipping_standard", "shipping_express"],
        "Unexpected selection",
    )
    blocked = checkout(m, p, 3300)
    check(
        blocked["status"] == "canceled" and len(blocked["trace"]) == 4,
        "Expected a blocked cart",
    )
    boundary = [{"amount": 4049, "latest": "2"}, {"amount": 3349, "latest": "7"}]
    check(
        choose(boundary, 4049) == boundary[0]
        and choose(boundary, 4048) == boundary[1]
        and choose([], 4100) is None,
        "Boundary test failed",
    )
    (ROOT / "blocked.json").write_text(json.dumps(blocked, indent=2) + "\n")
    (ROOT / "orders.json").write_text(json.dumps(orders, indent=2) + "\n")
    print("Two orders read back. Third cart blocked.")

    if models:
        from search import evaluate
        from src.data.product_catalog import PRODUCTS

        report = evaluate(PRODUCTS, models)
        print(report["metrics"])
        catalog = {}
        for product in PRODUCTS:
            sku = product["id"]
            record = {
                "name": product["name"],
                "price": product["price_cents"],
                "stock": product["stock_count"],
                "category": product["subcategory"],
            }
            for offer in ["NO_PROMO", "DISCOUNT_15_PCT"]:
                set_offer(sku, offer)
                record[offer] = checkout(m, p, 0, sku, preview=True)
            catalog[sku] = record
        report["catalog"] = catalog
        (ROOT / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
