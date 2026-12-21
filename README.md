# Can a shopping assistant keep a delivery promise on budget?

> “Send me the Classic Tee as fast as you can. Keep the total at or below $35, including tax and shipping.”

A $25 tee looks affordable even with express delivery if the assistant overlooks tax and shipping. The merchant quotes **$40.49** for express. This small client asks the merchant to price every delivery option before it requests a payment token.

![A $25 shirt plus $2.50 tax costs $33.49 with standard shipping or $40.49 with express shipping.](quotes.svg)

## One cart, three spending limits

| Spending limit | Decision | Delivery estimate | Checkout total | Result |
| ---: | --- | --- | ---: | --- |
| $35.00 | Standard | 5–7 business days | $33.49 | Completed with $1.51 left |
| $41.00 | Express | 2–3 business days | $40.49 | Completed with $0.51 left |
| $33.00 | Cancel | Neither option fits | — | Stopped before payment delegation |

[Inspect both confirmed orders](orders.json) · [Inspect the canceled session](blocked.json) · [Read the client](run.py)

## Where the decision happens

1. Open a checkout session using the [NVIDIA Retail Agentic Commerce Blueprint](https://github.com/NVIDIA-AI-Blueprints/Retail-Agentic-Commerce/tree/83c5f221baa8ec95bf4104d62b076c43199a13cd). Request each shipping option in turn and read the merchant's total in cents.
2. Keep quotes at or below the spending limit. Choose the earliest latest-delivery date, breaking ties by cost. Cancel if none qualify.
3. Re-select the winner because requesting a quote changes the session. Verify the amount again. Request a one-time sandbox payment token capped at that exact total.
4. Complete checkout and fetch the session again. Check the order identifier, shipping choice, total and completed state. The runner also checks the one-cent boundary between $40.48 and $40.49.

**Why re-select?** The last quote in this run was express. For the $35 shopper, the client had to switch the cart back to standard before requesting payment. Filtering a list of quotes alone would leave the wrong option in the merchant's cart.

## Reproduce locally

Use Git, uv and Python 3.12 on macOS or Linux. Run these commands from this repository.

```sh
git clone https://github.com/NVIDIA-AI-Blueprints/Retail-Agentic-Commerce.git ../retail-blueprint
git -C ../retail-blueprint checkout 83c5f221baa8ec95bf4104d62b076c43199a13cd
(cd ../retail-blueprint && uv sync --frozen --python 3.12)
../retail-blueprint/.venv/bin/python run.py ../retail-blueprint
```

The script creates a temporary SQLite database and replaces the two local result files on success. Order identifiers change on every run. Each trace records the request method, route, response code and checkout state or delegation step.

## Scope

This independent demo runs the Blueprint's merchant and simulated payment applications in-process through FastAPI TestClient. It uses a synthetic shopper and a standard test card. Promotions are fixed at zero and the post-purchase callback is disabled. No live payment, shipment, model inference or GPU is involved. The shopper's request is represented by a numeric spending limit and a fixed speed preference. The client enforces that limit. The demo does not establish that a payment processor would enforce it independently.
