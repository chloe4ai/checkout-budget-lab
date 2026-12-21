"""Require structured constraints and explicit product confirmation before tokenization."""


def decide(ids, catalog, *, confirmed, cap, days, unavailable=(), offer="NO_PROMO"):
    if not ids or confirmed is None or confirmed != ids[0]:
        return {"decision": "confirm product"}
    item = catalog[confirmed]
    if confirmed in unavailable or item["stock"] < 1:
        return {"decision": "ask about substitution"}
    options = [
        q for q in item[offer] if int(q["eta"].split()[0].split("-")[-1]) <= days
    ]
    if not options:
        return {"decision": "ask about deadline"}
    affordable = [q for q in options if q["amount"] <= cap]
    if not affordable:
        return {"decision": "ask about budget"}
    pick = min(
        affordable, key=lambda q: (int(q["eta"].split()[0].split("-")[-1]), q["amount"])
    )
    return {
        "decision": "revalidate",
        "sku": confirmed,
        "option": pick["option"],
        "amount": pick["amount"],
    }
