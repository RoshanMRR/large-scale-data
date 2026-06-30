"""
generate_data.py

Generates a large synthetic e-commerce transactions dataset, written in
streaming chunks so memory usage stays flat regardless of target size
(this is the same pattern you'd use to generate or transform data that's
too big to hold in memory at once).

Usage:
    python src/generate_data.py --rows 3000000 --out data/transactions.csv
"""
import argparse
import csv
import os
import random
from datetime import datetime, timedelta

import numpy as np

CATEGORIES = [
    "electronics", "home_kitchen", "apparel", "books", "beauty",
    "sports_outdoors", "toys_games", "grocery", "automotive", "office",
]
COUNTRIES = [
    "US", "GB", "DE", "FR", "IN", "BR", "CA", "AU", "JP", "MX",
    "ES", "IT", "NL", "SE", "PL",
]
CHANNELS = ["web", "mobile_app", "marketplace", "in_store"]

# Roughly realistic price bands per category (lognormal mu, sigma)
PRICE_PARAMS = {
    "electronics": (4.8, 0.7),
    "home_kitchen": (3.4, 0.6),
    "apparel": (3.0, 0.5),
    "books": (2.4, 0.4),
    "beauty": (2.8, 0.5),
    "sports_outdoors": (3.6, 0.6),
    "toys_games": (3.0, 0.5),
    "grocery": (1.8, 0.4),
    "automotive": (4.2, 0.7),
    "office": (2.6, 0.5),
}

START_DATE = datetime(2023, 1, 1)
END_DATE = datetime(2025, 12, 31)
TOTAL_SECONDS = int((END_DATE - START_DATE).total_seconds())


def generate_chunk(n, rng, n_customers, n_products):
    categories = rng.choice(CATEGORIES, size=n)
    countries = rng.choice(COUNTRIES, size=n, p=_country_weights())
    channels = rng.choice(CHANNELS, size=n, p=[0.45, 0.30, 0.18, 0.07])
    customer_ids = rng.integers(1, n_customers + 1, size=n)
    product_ids = rng.integers(1, n_products + 1, size=n)
    quantities = rng.integers(1, 6, size=n)

    prices = np.empty(n, dtype=np.float64)
    for cat in CATEGORIES:
        mask = categories == cat
        count = mask.sum()
        if count == 0:
            continue
        mu, sigma = PRICE_PARAMS[cat]
        prices[mask] = np.round(rng.lognormal(mu, sigma, size=count), 2)

    offsets = rng.integers(0, TOTAL_SECONDS, size=n)
    timestamps = [START_DATE + timedelta(seconds=int(o)) for o in offsets]

    discount_flags = rng.random(n) < 0.12
    discount_pct = np.where(discount_flags, np.round(rng.uniform(0.05, 0.4, size=n), 2), 0.0)

    revenue = np.round(prices * quantities * (1 - discount_pct), 2)

    return {
        "timestamp": timestamps,
        "customer_id": customer_ids,
        "product_id": product_ids,
        "category": categories,
        "country": countries,
        "channel": channels,
        "quantity": quantities,
        "unit_price": prices,
        "discount_pct": discount_pct,
        "revenue": revenue,
    }


def _country_weights():
    # US/GB/DE skewed heavier, long tail for the rest -- normalized to sum to 1
    base = np.array([22, 12, 10, 8, 9, 7, 6, 6, 5, 4, 4, 3, 2, 1, 1], dtype=np.float64)
    return base / base.sum()


def main():
    parser = argparse.ArgumentParser(description="Generate a large synthetic transactions CSV.")
    parser.add_argument("--rows", type=int, default=3_000_000, help="Total number of rows to generate")
    parser.add_argument("--chunk-size", type=int, default=250_000, help="Rows generated per streaming chunk")
    parser.add_argument("--out", type=str, default="data/transactions.csv", help="Output CSV path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--customers", type=int, default=120_000, help="Distinct customer pool size")
    parser.add_argument("--products", type=int, default=8_000, help="Distinct product pool size")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rng = np.random.default_rng(args.seed)

    columns = [
        "timestamp", "customer_id", "product_id", "category", "country",
        "channel", "quantity", "unit_price", "discount_pct", "revenue",
    ]

    written = 0
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        while written < args.rows:
            n = min(args.chunk_size, args.rows - written)
            chunk = generate_chunk(n, rng, args.customers, args.products)
            rows = zip(*[chunk[c] for c in columns])
            writer.writerows(rows)
            written += n
            print(f"  wrote {written:,} / {args.rows:,} rows", flush=True)

    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"Done. {args.out} — {written:,} rows, {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
