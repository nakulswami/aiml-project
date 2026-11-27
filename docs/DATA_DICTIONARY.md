# Data dictionary

## Raw sample columns (`data/raw/fraud_transactions.csv`)

| Column | Type | Description |
| --- | --- | --- |
| `transaction_id` | string | Source transaction number (`trans_num`), unique per row |
| `customer_id` | string | Source card number used as an opaque customer identifier |
| `timestamp` | datetime | Transaction date/time |
| `amount` | float | Transaction amount in USD |
| `merchant` | string | Merchant name; source `fraud_` prefix removed |
| `merchant_category` | category | One of 14 source merchant categories |
| `city` | string | Customer's city |
| `state` | string | Customer's US state (2-letter code) |
| `customer_lat` | float | Customer latitude |
| `customer_long` | float | Customer longitude |
| `merchant_lat` | float | Merchant latitude |
| `merchant_long` | float | Merchant longitude |
| `city_population` | int | Customer city population |
| `customer_age` | float | Age at transaction time, derived from DOB, clipped to 18–100 |
| `gender` | category | `F` / `M` (fallback `Unknown` after cleaning) |
| `is_fraud` | int | Target: 1 = fraud, 0 = legitimate |
| `data_origin` | string | Provenance marker, `sparkov_public_sample_v1` |

Dropped direct identifiers: `first`, `last`, `street`, `zip`, `job`, `dob`, `unix_time`,
`Unnamed: 0`.

## Engineered features (31 total)

### Numeric (28)

| Feature | Description |
| --- | --- |
| `amount` | Raw transaction amount |
| `amount_log` | `log1p(amount)` |
| `customer_age` | Age at transaction time |
| `city_population` | Customer city population |
| `txn_hour` | Hour of day (0–23) |
| `txn_day_of_week` | Day of week (0 = Monday) |
| `is_weekend` | 1 if Saturday/Sunday |
| `is_night` | 1 if hour is 22–23 or 0–3 |
| `distance_from_home_km` | Haversine distance from customer to merchant |
| `prior_txn_count` | Number of earlier transactions for this customer |
| `prior_avg_amount` | Mean amount of earlier transactions |
| `prior_std_amount` | Standard deviation of earlier amounts |
| `amount_deviation_ratio` | Current amount / (prior average + 1) |
| `amount_zscore` | (Current amount − prior mean) / prior std |
| `amount_deviation_pct` | Percentage deviation from prior mean |
| `hour_deviation` | Circular distance from current hour to prior mean hour |
| `prior_avg_distance_km` | Mean earlier distance from home |
| `distance_deviation_ratio` | Current distance / (prior mean distance + 1) |
| `merchant_familiarity` | Share of earlier transactions at this merchant |
| `city_familiarity` | Share of earlier transactions in this city |
| `category_familiarity` | Share of earlier transactions in this category |
| `txn_velocity_24h` | Number of earlier transactions in the previous 24 hours |
| `hours_since_last_txn` | Hours since the customer's previous transaction |
| `is_new_merchant` | 1 if merchant never seen in prior history |
| `is_new_city` | 1 if city never seen in prior history |
| `is_new_state` | 1 if state never seen in prior history |
| `is_unusual_hour` | 1 if hour is more than 2× prior hour std from the mean |
| `has_history` | 1 if the customer has at least one earlier transaction |

### Categorical (3)

| Feature | Description |
| --- | --- |
| `merchant_category` | Source category, fallback `Other` |
| `gender` | `F` / `M`, fallback `Unknown` |
| `state` | US state code, fallback `Unknown` |

## Columns deliberately excluded from features

- `is_fraud` — target.
- `transaction_id`, `customer_id` — identifiers.
- `timestamp` — used to order rows and derive calendar features, but raw timestamps are not fed
  to the model.
- `merchant`, `city` — high-cardinality raw strings; familiarity features are used instead.
- `customer_lat`, `customer_long`, `merchant_lat`, `merchant_long` — used only to compute distance.
- `data_origin` — provenance marker.

## Derived/UI-only artifacts

- `data/raw/city_coordinates.json` — city/state → mean merchant coordinates and population for the
  demo form.
- `models/explanation_background.json` — median/mode values used for local occlusion explanations.
- `models/customer_profiles.joblib` — per-customer baselines built from the training split.
