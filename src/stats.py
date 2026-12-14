import statistics
from collections import Counter
from datetime import datetime, timezone

CURRENCY = {"in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD",
            "sg": "SGD", "nz": "NZD", "za": "ZAR", "br": "BRL", "mx": "MXN",
            "pl": "PLN", "ch": "CHF"}
HOURS_PER_YEAR = 2080


def _age_days(created: str):
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
        return max(0, (datetime.now(timezone.utc) - dt).days)
    except Exception:
        return None


def compute_stats(postings: list[dict], country: str) -> dict:
    n = len(postings)
    ages = [a for a in (_age_days(p["created"]) for p in postings) if a is not None]
    employers = Counter(p["company"] for p in postings if p["company"] != "Unknown")

    mids, hourly_fixed, dropped = [], 0, 0
    for p in postings:
        lo, hi = p.get("salary_min"), p.get("salary_max")
        vals = [v for v in (lo, hi) if v]
        if not vals:
            continue
        mid = sum(vals) / len(vals)
        if mid < 500:                      # looks hourly -> annualise
            mid *= HOURS_PER_YEAR
            hourly_fixed += 1
        if mid < 1000:                     # implausible, drop
            dropped += 1
            continue
        mids.append(mid)

    comp = {"currency": CURRENCY.get(country.lower(), "local currency"),
            "period": "annual", "postings_with_pay": len(mids),
            "disclosure_share": round(len(mids) / n, 3) if n else 0.0,
            "hourly_converted": hourly_fixed, "dropped_implausible": dropped,
            "median": None, "p25": None, "p75": None}
    if mids:
        comp["median"] = round(statistics.median(mids))
        if len(mids) >= 4:
            q = statistics.quantiles(mids, n=4, method="inclusive")
            comp["p25"], comp["p75"] = round(q[0]), round(q[2])

    return {
        "n_postings": n,
        "demand": {
            "median_age_days": statistics.median(ages) if ages else None,
            "posted_last_7_days": sum(a <= 7 for a in ages),
            "top_employers": employers.most_common(8),
        },
        "compensation": comp,
    }