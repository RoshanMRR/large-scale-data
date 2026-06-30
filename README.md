# Large-Scale Transactions Pipeline

A synthetic e-commerce dataset (millions of rows) plus a chunked analysis pipeline that processes it **without ever loading the full file into memory**. This is a working demonstration of the techniques you reach for before "just buy a bigger machine" or "stand up a real database": chunked reads, dtype downcasting, incremental aggregation, and single-pass processing.

## What's included

- `src/generate_data.py` — streams a synthetic dataset of e-commerce transactions to CSV in chunks (so generation itself stays memory-light, regardless of target size)
- `src/analyze.py` — reads the CSV back in chunks, aggregates revenue by category/country/channel/month, finds top customers, and renders charts + a markdown summary
- `data/transactions_sample.csv` — a 5,000-row sample committed to the repo so you can inspect the schema without generating anything
- `output/` — example output from a real 2,000,000-row run (charts, CSVs, summary)

## Proof it scales

A real run against 2,000,000 rows (134.8 MB CSV) on a single core:

| metric | value |
|---|---|
| rows processed | 2,000,000 |
| peak memory held at once | **6.3 MB** (one chunk — not the 134.8 MB file) |
| total processing time | 3.5s |

That peak-memory number is the headline: it stays roughly flat whether the file is 100MB or 100GB, because only one chunk is ever resident in memory. Pandas' `chunksize` reader plus incremental `Series.add(..., fill_value=0)` aggregation across chunks is what makes that possible — see `process()` in `src/analyze.py`.

## Techniques demonstrated

1. **Chunked reading** — `pd.read_csv(..., chunksize=N)` turns the file into an iterator of small DataFrames instead of one giant one.
2. **Dtype downcasting** — explicit `dtype=` map uses `category` for low-cardinality strings and `int32`/`float32` instead of 64-bit defaults, cutting per-row memory significantly.
3. **Incremental aggregation** — running `Series` are merged chunk-by-chunk with `.add(fill_value=0)` rather than concatenating chunks and aggregating once at the end.
4. **Single pass, multiple metrics** — every chunk is visited exactly once and contributes to all aggregates in that pass, rather than re-reading the file per question.

These are the same ideas SQL engines and tools like Dask/Spark automate for you — this project does them by hand so the mechanics are visible.

## Getting started

```bash
pip install -r requirements.txt

# Generate a large dataset (defaults to 3,000,000 rows, ~200MB)
python src/generate_data.py --rows 3000000 --out data/transactions.csv

# Run the chunked analysis
python src/analyze.py --csv data/transactions.csv --out output
```

Both scripts take `--help` for the full set of options (row counts, chunk size, customer/product pool sizes, random seed).

To try it on the committed sample without generating anything:

```bash
python src/analyze.py --csv data/transactions_sample.csv --out output_sample --chunk-size 1000
```

## Dataset schema

| column | type | notes |
|---|---|---|
| `timestamp` | datetime | order time, 2023-01-01 to 2025-12-31 |
| `customer_id` | int | synthetic customer pool |
| `product_id` | int | synthetic product pool |
| `category` | category | 10 product categories |
| `country` | category | 15 countries, weighted (US/GB/DE heaviest) |
| `channel` | category | web / mobile_app / marketplace / in_store |
| `quantity` | int | 1–5 units |
| `unit_price` | float | category-specific lognormal distribution |
| `discount_pct` | float | 0, or 5–40% on ~12% of orders |
| `revenue` | float | `unit_price * quantity * (1 - discount_pct)` |

## Project structure

```
src/
  generate_data.py    # streaming synthetic data generator
  analyze.py           # chunked aggregation + chart/report generation
data/
  transactions_sample.csv   # 5,000-row sample (committed)
  transactions.csv           # full dataset (gitignored, regenerate locally)
output/
  *.png, *.csv, summary.md   # example output from a 2M-row run
```

## License

MIT — do whatever you'd like with it.
