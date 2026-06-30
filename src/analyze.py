"""
analyze.py

Processes a large transactions CSV WITHOUT loading it all into memory at once.
Demonstrates the core large-scale-data techniques you reach for before you need
a real database or a distributed engine:

  1. Chunked reading (pandas `chunksize`) so peak memory stays flat as file size grows
  2. Dtype downcasting (categoricals, smaller ints/floats) to cut memory ~60-70%
  3. Incremental aggregation (running sums/counts merged chunk by chunk) instead of
     concatenating everything into one giant DataFrame
  4. A single pass over the file per metric group, not one pass per question

Usage:
    python src/analyze.py --csv data/transactions.csv --out output
"""
import argparse
import os
import time

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DTYPES = {
    "customer_id": "int32",
    "product_id": "int32",
    "category": "category",
    "country": "category",
    "channel": "category",
    "quantity": "int16",
    "unit_price": "float32",
    "discount_pct": "float32",
    "revenue": "float32",
}


def process(csv_path, chunk_size):
    revenue_by_category = pd.Series(dtype="float64")
    revenue_by_country = pd.Series(dtype="float64")
    revenue_by_channel = pd.Series(dtype="float64")
    revenue_by_month = pd.Series(dtype="float64")
    orders_by_category = pd.Series(dtype="int64")
    customer_spend = pd.Series(dtype="float64")  # accumulated across chunks

    total_rows = 0
    total_revenue = 0.0
    peak_chunk_mb = 0.0

    reader = pd.read_csv(
        csv_path,
        dtype=DTYPES,
        parse_dates=["timestamp"],
        chunksize=chunk_size,
    )

    for i, chunk in enumerate(reader):
        mem_mb = chunk.memory_usage(deep=True).sum() / (1024 * 1024)
        peak_chunk_mb = max(peak_chunk_mb, mem_mb)
        total_rows += len(chunk)
        total_revenue += chunk["revenue"].sum()

        month = chunk["timestamp"].dt.to_period("M").astype(str)

        revenue_by_category = revenue_by_category.add(
            chunk.groupby("category", observed=True)["revenue"].sum(), fill_value=0
        )
        revenue_by_country = revenue_by_country.add(
            chunk.groupby("country", observed=True)["revenue"].sum(), fill_value=0
        )
        revenue_by_channel = revenue_by_channel.add(
            chunk.groupby("channel", observed=True)["revenue"].sum(), fill_value=0
        )
        revenue_by_month = revenue_by_month.add(
            chunk.groupby(month)["revenue"].sum(), fill_value=0
        )
        orders_by_category = orders_by_category.add(
            chunk.groupby("category", observed=True).size(), fill_value=0
        )
        customer_spend = customer_spend.add(
            chunk.groupby("customer_id")["revenue"].sum(), fill_value=0
        )

        print(f"  chunk {i + 1}: {len(chunk):,} rows ({mem_mb:.1f} MB in memory) — running total {total_rows:,}", flush=True)

    revenue_by_month = revenue_by_month.sort_index()
    top_customers = customer_spend.sort_values(ascending=False).head(20)

    return {
        "total_rows": total_rows,
        "total_revenue": total_revenue,
        "peak_chunk_mb": peak_chunk_mb,
        "revenue_by_category": revenue_by_category.sort_values(ascending=False),
        "revenue_by_country": revenue_by_country.sort_values(ascending=False),
        "revenue_by_channel": revenue_by_channel.sort_values(ascending=False),
        "revenue_by_month": revenue_by_month,
        "orders_by_category": orders_by_category.sort_values(ascending=False),
        "top_customers": top_customers,
    }


def make_charts(results, out_dir):
    plt.style.use("dark_background")
    accent = "#ff6b4a"

    def bar_chart(series, title, fname, color=accent, horizontal=False):
        fig, ax = plt.subplots(figsize=(8, 5))
        if horizontal:
            ax.barh(series.index.astype(str), series.values, color=color)
            ax.invert_yaxis()
        else:
            ax.bar(series.index.astype(str), series.values, color=color)
            plt.xticks(rotation=45, ha="right")
        ax.set_title(title, fontsize=13)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, fname), dpi=130)
        plt.close(fig)

    bar_chart(results["revenue_by_category"], "Revenue by category", "revenue_by_category.png", horizontal=True)
    bar_chart(results["revenue_by_country"].head(10), "Revenue by country (top 10)", "revenue_by_country.png")
    bar_chart(results["revenue_by_channel"], "Revenue by channel", "revenue_by_channel.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    rbm = results["revenue_by_month"]
    ax.plot(rbm.index, rbm.values, color=accent, linewidth=2)
    ax.fill_between(range(len(rbm)), rbm.values, color=accent, alpha=0.15)
    ax.set_title("Monthly revenue trend")
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=60, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "revenue_by_month.png"), dpi=130)
    plt.close(fig)


def write_summary(results, out_dir, elapsed):
    lines = []
    lines.append("# Analysis summary\n")
    lines.append(f"- Rows processed: **{results['total_rows']:,}**")
    lines.append(f"- Total revenue: **${results['total_revenue']:,.2f}**")
    lines.append(f"- Peak memory held at once: **{results['peak_chunk_mb']:.1f} MB** (one chunk, not the whole file)")
    lines.append(f"- Processing time: **{elapsed:.1f}s**\n")

    lines.append("## Revenue by category")
    for cat, val in results["revenue_by_category"].items():
        lines.append(f"- {cat}: ${val:,.0f}")

    lines.append("\n## Revenue by channel")
    for ch, val in results["revenue_by_channel"].items():
        lines.append(f"- {ch}: ${val:,.0f}")

    lines.append("\n## Top 5 countries by revenue")
    for c, val in results["revenue_by_country"].head(5).items():
        lines.append(f"- {c}: ${val:,.0f}")

    lines.append("\n## Top 10 customers by lifetime spend")
    for cust_id, val in results["top_customers"].head(10).items():
        lines.append(f"- customer #{int(cust_id)}: ${val:,.2f}")

    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Analyze a large transactions CSV in chunks.")
    parser.add_argument("--csv", type=str, default="data/transactions.csv")
    parser.add_argument("--out", type=str, default="output")
    parser.add_argument("--chunk-size", type=int, default=200_000)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    start = time.time()
    results = process(args.csv, args.chunk_size)
    elapsed = time.time() - start

    results["top_customers"].rename("lifetime_revenue").to_csv(os.path.join(args.out, "top_customers.csv"))
    results["revenue_by_category"].rename("revenue").to_csv(os.path.join(args.out, "revenue_by_category.csv"))
    results["revenue_by_month"].rename("revenue").to_csv(os.path.join(args.out, "revenue_by_month.csv"))

    make_charts(results, args.out)
    write_summary(results, args.out, elapsed)

    print(f"\nDone in {elapsed:.1f}s. Peak per-chunk memory: {results['peak_chunk_mb']:.1f} MB")
    print(f"Outputs written to {args.out}/")


if __name__ == "__main__":
    main()
