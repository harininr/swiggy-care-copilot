# Data Audit Report (Part A)

## 1. Raw Dataset Overview
- **Raw shape (`data/raw/orders.csv`)**: `4080` rows x `21` columns
- **Exact duplicate rows**: `80`
- **Deduplicated unique orders**: `4000`
- **Distinct customers**: `1048`
- **Target positive count (`refund_requested == 1`)**: `427` (`10.675%`)

## 2. Schema, Data Types, and Missing Values (Raw Orders)
| column | dtype | missing_count |
| --- | --- | --- |
| order_id | str | 0 |
| customer_id | str | 0 |
| order_date | str | 0 |
| order_hour | int64 | 0 |
| city | str | 0 |
| city_tier | str | 0 |
| cuisine_category | str | 0 |
| membership_level | str | 0 |
| payment_mode | str | 0 |
| weather | str | 0 |
| items_count | int64 | 0 |
| order_value_inr | int64 | 0 |
| delivery_distance_km | float64 | 0 |
| promised_eta_min | int64 | 0 |
| actual_delivery_min | int64 | 0 |
| restaurant_rating | float64 | 169 |
| customer_age | float64 | 195 |
| customer_tenure_days | int64 | 0 |
| orders_last_90d | int64 | 0 |
| avg_order_value_inr | int64 | 0 |
| refund_requested | int64 | 0 |

## 3. Numeric Summary Statistics (`df.describe()` on Raw Orders)
| column | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| order_hour | 4080.00 | 17.28 | 3.78 | 10.00 | 14.00 | 18.00 | 20.00 | 23.00 |
| items_count | 4080.00 | 3.59 | 1.58 | 1.00 | 2.00 | 3.00 | 5.00 | 9.00 |
| order_value_inr | 4080.00 | 397.34 | 370.40 | 95.00 | 244.75 | 312.00 | 430.00 | 8874.00 |
| delivery_distance_km | 4080.00 | 4.13 | 2.37 | 0.40 | 2.40 | 3.70 | 5.40 | 14.00 |
| promised_eta_min | 4080.00 | 36.51 | 9.92 | 15.00 | 29.00 | 35.00 | 42.00 | 80.00 |
| actual_delivery_min | 4080.00 | 50.96 | 18.84 | 13.00 | 39.00 | 49.00 | 59.00 | 290.00 |
| restaurant_rating | 3911.00 | 4.08 | 0.49 | 2.50 | 3.70 | 4.10 | 4.40 | 5.00 |
| customer_age | 3885.00 | 40.80 | 13.89 | 18.00 | 28.00 | 41.00 | 53.00 | 65.00 |
| customer_tenure_days | 4080.00 | 557.57 | 293.42 | 3.00 | 417.75 | 588.00 | 755.00 | 1309.00 |
| orders_last_90d | 4080.00 | 10.91 | 5.78 | 1.00 | 5.00 | 13.00 | 15.00 | 22.00 |
| avg_order_value_inr | 4080.00 | 370.72 | 184.17 | 156.00 | 262.00 | 298.50 | 355.00 | 963.00 |
| refund_requested | 4080.00 | 0.11 | 0.31 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |

## 4. Cleaning Decisions (`src/data.py: clean_orders`)
- **Deduplication**: Removed `80` exact duplicate rows using `drop_duplicates(keep="first")`, leaving `4000` unique orders (`4000` unique `order_id` values) and `0` remaining missing values after imputation.
- **Date parsing**: Converted `order_date` from string to `datetime64` with explicit format `"%d-%m-%Y"` so day-first Indian dates are never misparsed as month-first.
- **Missing value imputation**:
  - `restaurant_rating` (`169` missing raw cells; `165` after deduplication): Filled with the deduplicated median (`4.1`). The rating distribution is bounded in `[2.5, 5.0]` and left-skewed, so the median is robust to extreme low ratings and keeps imputed values on the observed rating scale.
  - `customer_age` (`195` missing raw cells; `189` after deduplication): Filled with the deduplicated median (`41.0`). Using the median avoids fractional distortion and resists skew compared with the mean.
- **Outlier handling (`is_high_value_order`)**: Flagged `410` orders (`10.25%`) outside the 1.5 x IQR fences of `order_value_inr` using the boolean column `is_high_value_order` instead of deleting rows. Deleting these rows would be wrong because high-value orders (including legitimate bulk/premium orders and injected extremes) are real operational events that carry refund-risk signal and must still be scored at inference time.

## 5. Feature Engineering Decisions (`src/features.py: build_features`)
- **Distance binning (`distance_band`)**: Manually defined bin edges `[0.0, 3.0, 6.0, 10.0, inf]` with labels `["0-3km", "3-6km", "6-10km", "10+km"]` (`include_lowest=True`), covering the full `[0.4, 14.0]` km range and any larger unseen distances with zero missing bands.
- **Ordinal encoding (`membership_level_code`)**: Mapped explicitly as `Basic: 0`, `Silver: 1`, `Gold: 2` (`Basic < Silver < Gold`). Alphabetical integer encoding (`Basic=0, Gold=1, Silver=2`) would be wrong because it places `Gold` between `Basic` and `Silver`, reversing the true monotonic order of loyalty tier and order frequency.
- **No scaling in `build_features`**: Numeric scaling is deferred to Part B (`src/train.py`), where `StandardScaler` is fitted strictly on the 80% training split and applied to the 20% test split so no test-set mean or variance leaks into training. Known simplification: the Part A imputation medians, IQR outlier bounds, and Part B clustering statistics are computed across all rows by design.
