# Raw data provenance

## Source

This directory contains a **customer-level sample** of the public **Sparkov synthetic credit-card
transactions** dataset, mirrored on Hugging Face:

- Dataset page: <https://huggingface.co/datasets/santosh3110/credit_card_fraud_transactions>
- Direct zip: <https://huggingface.co/datasets/santosh3110/credit_card_fraud_transactions/resolve/main/credit_card_fraud_transactions.zip>
- Upstream distribution: Kaggle “Credit Card Fraud Detection” (`kartik2112/fraud-detection`)
- Licence declared by the mirror: Apache-2.0

The data is **synthetic**. Sparkov generated simulated card transactions; these are not real
people, cards or banks. Do not describe the sample as real bank data.

## Committed sample

| Property | Value |
| --- | --- |
| Rows | 126,337 |
| Customers | 100 |
| Frauds | 545 (0.431%) |
| Period | 2019-01-01 00:14 → 2020-03-10 16:07 |
| Seed | 42 |
| File | `fraud_transactions.csv` (≈24.8 MB) |

The source has 1,048,575 rows, 943 customers and 6,006 frauds (0.573%). The sample keeps **all
transactions for 100 randomly selected customers**, so per-customer history is intact.

## Regenerate exactly

```powershell
Invoke-WebRequest `
  -Uri "https://huggingface.co/datasets/santosh3110/credit_card_fraud_transactions/resolve/main/credit_card_fraud_transactions.zip" `
  -OutFile "$env:TEMP\credit_card_fraud_transactions.zip"

python -m scripts.prepare_dataset `
  --input "$env:TEMP\credit_card_fraud_transactions.zip" `
  --customers 100 `
  --seed 42
```

The script writes:

- `fraud_transactions.csv` — curated transaction sample
- `source_metadata.json` — source URL, counts, sampling method, privacy decisions
- `city_coordinates.json` — city/state → mean merchant coordinates and population for the web form

## Privacy decisions

Dropped columns: `first`, `last`, `street`, `zip`, `job`, `dob`, `unix_time`, `Unnamed: 0`.
`customer_age` is derived from date of birth at transaction time and DOB is not retained. The
source's universal `fraud_` merchant prefix was removed because it is constant and carries no
predictive information. Customer IDs are the source card numbers, retained only as opaque
identifiers; they are not linked to real people.

## Schema notes

- `customer_id` must be read as **string**; numeric parsing can turn long card numbers into
  scientific notation.
- `timestamp` is the transaction date/time (no timezone in the source).
- `is_fraud` is the target and must never be used as a feature.
- The dataset has **no device, IP, channel or payment-method fields**.

See [`docs/DATA_DICTIONARY.md`](../../docs/DATA_DICTIONARY.md) for all columns and engineered
features.
