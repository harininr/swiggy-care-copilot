# Exploratory Data Analysis Findings (Part A)

Computed on the `4000` unique deduplicated orders (`1048` distinct customers).

## (a) Five-Number Summary & Skewness
| column | min | q1 | median | q3 | max | skewness |
| --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 95.0000 | 245.0000 | 311.0000 | 429.0000 | 8874.0000 | 12.5939 |
| delivery_distance_km | 0.4000 | 2.4000 | 3.7000 | 5.4000 | 14.0000 | 1.0649 |
| actual_delivery_min | 13.0000 | 39.0000 | 49.0000 | 59.0000 | 290.0000 | 2.5992 |
| restaurant_rating | 2.5000 | 3.7000 | 4.1000 | 4.4000 | 5.0000 | -0.1368 |

- **Most skewed column**: `order_value_inr` (skewness = `12.5939`), because a long right tail of extreme high values (including the 8 injected orders between INR 4,500 and 9,000 plus premium-segment orders) stretches the upper range far past the median (`311.0`).

## (b) Outliers by the 1.5 x IQR Rule (`Q1 - 1.5*IQR`, `Q3 + 1.5*IQR`)
| column | q1 | q3 | iqr | lower_fence | upper_fence | outliers_below | outliers_above | total_outliers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 245.0000 | 429.0000 | 184.0000 | -31.0000 | 705.0000 | 0 | 410 | 410 |
| delivery_distance_km | 2.4000 | 5.4000 | 3.0000 | -2.1000 | 9.9000 | 0 | 105 | 105 |
| actual_delivery_min | 39.0000 | 59.0000 | 20.0000 | 9.0000 | 89.0000 | 0 | 105 | 105 |
| restaurant_rating | 3.7000 | 4.4000 | 0.7000 | 2.6500 | 5.4500 | 12 | 0 | 12 |

## (c) Correlation of Numeric Features with `refund_requested` (Sorted by `|r|`)
| feature | pearson_corr_with_refund_requested |
| --- | --- |
| actual_delivery_min | 0.3323 |
| restaurant_rating | -0.1226 |
| order_hour | 0.0784 |
| items_count | 0.0503 |
| avg_order_value_inr | 0.0366 |
| orders_last_90d | -0.0364 |
| customer_tenure_days | -0.0175 |
| delivery_distance_km | 0.0161 |
| promised_eta_min | 0.0143 |
| customer_age | -0.0074 |
| order_value_inr | 0.0032 |

## (d) Refund Rate by `city_tier`, `payment_mode`, and `weather`
### By `city_tier`
| city_tier | orders | refunds | refund_rate | refund_rate_pct |
| --- | --- | --- | --- | --- |
| Metro | 3183 | 320 | 0.10 | 10.05 |
| Tier-2 | 817 | 107 | 0.13 | 13.10 |

### By `payment_mode`
| payment_mode | orders | refunds | refund_rate | refund_rate_pct |
| --- | --- | --- | --- | --- |
| Card | 743 | 80 | 0.11 | 10.77 |
| Cash on Delivery | 694 | 84 | 0.12 | 12.10 |
| UPI | 2157 | 217 | 0.10 | 10.06 |
| Wallet | 406 | 46 | 0.11 | 11.33 |

### By `weather`
| weather | orders | refunds | refund_rate | refund_rate_pct |
| --- | --- | --- | --- | --- |
| Clear | 3230 | 314 | 0.10 | 9.72 |
| Rain | 770 | 113 | 0.15 | 14.68 |
