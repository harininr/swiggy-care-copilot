# Refund-Risk Modelling Report (Part B)

## 1. Customer Segmentation (`src/segments.py`)
### K-Means Evaluation (`K = 2..6`, `random_state=42`)
| k | inertia | silhouette |
| --- | --- | --- |
| 2.0000 | 1473.6338 | 0.5337 |
| 3.0000 | 465.9061 | 0.7000 |
| 4.0000 | 362.4480 | 0.5825 |
| 5.0000 | 305.2331 | 0.5777 |
| 6.0000 | 260.3505 | 0.4919 |

- **Chosen `K = 3`**: Inertia drops sharply from `1473.63` at `K=2` to `465.91` at `K=3` (a 68.4% reduction) before flattening into smaller marginal drops for `K=4..6`. At the same time, the silhouette score peaks strongly at `K=3` (`0.7000` vs `0.5337` at `K=2` and `0.5825` at `K=4`), confirming three well-separated customer cohorts.

### Segment Profile (`K = 3`)
| segment | customers | mean_orders_last_90d | mean_avg_order_value_inr | mean_customer_tenure_days | orders | order_refund_rate |
| --- | --- | --- | --- | --- | --- | --- |
| Frequent Regulars | 412 | 14.0049 | 278.5850 | 704.5728 | 2605 | 0.0990 |
| High-Value Loyalists | 270 | 5.1222 | 740.0037 | 510.9926 | 720 | 0.1278 |
| New Occasional | 366 | 2.2213 | 325.9481 | 60.9863 | 675 | 0.1141 |

- Segments are saved to `data/processed/customer_segments.csv`, joined to `data/processed/orders_model.csv`, and persisted with the fitted scaler and K-Means model in `models/segmenter.pkl`.

## 2. Train / Test Split (`80/20`, `random_state=42`, Stratified)
| split | total | no_refund_0 | refund_1 | refund_rate_pct |
| --- | --- | --- | --- | --- |
| Train (80%) | 3200 | 2858 | 342 | 10.688 |
| Test (20%) | 800 | 715 | 85 | 10.625 |

## 3. Baselines & Why Accuracy Is Misleading
- **Always-no-refund baseline test accuracy**: `0.8938` (`89.38%`).
- **Why accuracy is a poor measure**: Because `89.375%` of test orders are non-refunds, a trivial model that predicts `0` for every order achieves nearly `89.4%` accuracy while catching `0%` of actual refunds (recall = `0.0`). Care managers need precision, recall, F1, and ROC AUC to rank high-risk orders and balance intervention costs against missed refunds.

### Logistic Regression Baseline Test Confusion Matrix (threshold = 0.5)
| actual \ predicted | Pred 0 | Pred 1 |
| --- | --- | --- |
| Actual 0 (No Refund) | 713 | 2 |
| Actual 1 (Refund) | 67 | 18 |

- Test Precision = `0.9000`, Recall = `0.2118`, F1 = `0.3429`, ROC AUC = `0.7912`.

## 4. Untuned Models & 5-Fold Stratified Cross-Validation
| model | train_roc_auc | cv_roc_auc_mean | cv_roc_auc_std | train_minus_cv | test_precision | test_recall | test_f1 | test_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | 0.7892 | 0.7624 | 0.0248 | 0.0269 | 0.9000 | 0.2118 | 0.3429 | 0.7912 |
| RandomForest | 1.0000 | 0.7364 | 0.0219 | 0.2636 | 0.9412 | 0.1882 | 0.3137 | 0.7392 |
| XGBoost | 1.0000 | 0.7164 | 0.0162 | 0.2836 | 0.6522 | 0.1765 | 0.2778 | 0.7215 |

### Overfitting Assessment (Train ROC AUC vs. 5-Fold CV ROC AUC)
- **LogisticRegression**: train ROC AUC = `0.7892`, 5-fold CV ROC AUC = `0.7624` ± `0.0248`, gap = `0.0269` (mild overfitting).
- **RandomForest**: train ROC AUC = `1.0000`, 5-fold CV ROC AUC = `0.7364` ± `0.0219`, gap = `0.2636` (clear overfitting).
- **XGBoost**: train ROC AUC = `1.0000`, 5-fold CV ROC AUC = `0.7164` ± `0.0162`, gap = `0.2836` (clear overfitting).

## 5. Hyperparameter Tuning (5-Fold Stratified CV, `scoring="roc_auc"`)
- **Chosen CV metric**: `roc_auc`, because refund requests are imbalanced (`10.675%` positives) and `roc_auc` evaluates probability ranking across all possible operating thresholds before applying the asymmetric INR cost model.
- **Champion selection**: Selected strictly by 5-fold CV ROC AUC (`Tuned XGBoost`, CV ROC AUC = `0.7732`), not by test-set metrics.

| model | candidates_evaluated | cv_roc_auc | test_precision | test_recall | test_f1 | test_roc_auc | best_params |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RandomForest (GridSearchCV) | 36 | 0.7633 | 1.0000 | 0.1765 | 0.3000 | 0.7833 | {'clf__max_depth': 4, 'clf__min_samples_leaf': 10, 'clf__n_estimators': 300} |
| XGBoost (RandomizedSearchCV) | 25 | 0.7732 | 0.9412 | 0.1882 | 0.3137 | 0.7829 | {'clf__subsample': 1.0, 'clf__reg_lambda': 2.0, 'clf__n_estimators': 100, 'clf__min_child_weight': 10, 'clf__max_depth': 3, 'clf__learning_rate': 0.03, 'clf__colsample_bytree': 1.0} |

## 6. Decision Threshold & Cost Analysis (`15 * FP + 120 * FN` INR)
| threshold | tp | fp | fn | tn | precision | recall | f1 | total_cost_inr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2000 | 40.0000 | 67.0000 | 45.0000 | 648.0000 | 0.3738 | 0.4706 | 0.4167 | 6405.0000 |
| 0.3000 | 25.0000 | 19.0000 | 60.0000 | 696.0000 | 0.5682 | 0.2941 | 0.3876 | 7485.0000 |
| 0.4000 | 20.0000 | 2.0000 | 65.0000 | 713.0000 | 0.9091 | 0.2353 | 0.3738 | 7830.0000 |
| 0.5000 | 16.0000 | 1.0000 | 69.0000 | 714.0000 | 0.9412 | 0.1882 | 0.3137 | 8295.0000 |

- **Selected operating threshold (`RISK_THRESHOLD`)**: `0.2` (lowest total test cost = INR `6405`).
- **Limitation note**: This threshold choice is explicitly made by evaluating the test-set threshold-cost table above (an acknowledged test-set exception in the brief; in production, thresholds should be tuned on out-of-fold validation probabilities).

## 7. Regularization & Feature Interpretation
### L1 vs. L2 Logistic Regression (`solver="saga"`, `alpha=1.0`, `StandardScaler` on train only)
| regularization | solver | total_features | exact_zero_coefs |
| --- | --- | --- | --- |
| L2 (l1_ratio=0.0, alpha=1.0) | saga | 40 | 0 |
| L1 (l1_ratio=1.0, alpha=1.0) | saga | 40 | 9 |

- Note: Passing an L1 penalty (`l1_ratio=1.0`) with the default `lbfgs` solver raises a `ValueError`, so `solver="saga"` was used.
- **Features removed (exact zero coefficient) by L1**: `delivery_distance_km`, `promised_eta_min`, `delay_ratio`, `value_per_item`, `cuisine_category_North Indian`, `payment_mode_Wallet`, `distance_band_3-6km`, `segment_Frequent Regulars`, `segment_High-Value Loyalists`.

### Random Forest OOB Score & Top-10 Importance vs. Test Permutation Importance (`scoring="roc_auc"`)
- **Baseline Random Forest OOB score**: `0.9047`.

| feature | impurity_importance | perm_roc_auc_mean | perm_roc_auc_std |
| --- | --- | --- | --- |
| delay_ratio | 0.1091 | 0.0311 | 0.0168 |
| delay_min | 0.1005 | 0.0291 | 0.0159 |
| actual_delivery_min | 0.0897 | 0.0057 | 0.0105 |
| value_per_item | 0.0558 | -0.0027 | 0.0085 |
| order_value_inr | 0.0551 | -0.0060 | 0.0078 |
| avg_order_value_inr | 0.0538 | -0.0017 | 0.0071 |
| delivery_distance_km | 0.0531 | -0.0050 | 0.0090 |
| customer_tenure_days | 0.0527 | 0.0084 | 0.0041 |
| restaurant_rating | 0.0497 | 0.0213 | 0.0089 |
| promised_eta_min | 0.0459 | -0.0087 | 0.0070 |

- **Business sense**: The top features (`delay_min`, `delay_ratio`, `actual_delivery_min`, `restaurant_rating`) make direct operational sense because late deliveries and poor restaurant quality are the primary drivers of customer refund requests.
- **Low-signal features under permutation importance (`scoring="roc_auc"`)**: `value_per_item`, `order_value_inr`, `avg_order_value_inr`, `delivery_distance_km`, `promised_eta_min` (high impurity importance on continuous identifiers/proxies such as `order_value_inr`, `avg_order_value_inr`, or `customer_age` overstates signal when test-set ROC AUC permutation drop is near zero or negative).

## 8. Fairness Audit (`city_tier`: Metro vs. Tier-2 at `RISK_THRESHOLD = 0.2`)
| city_tier | n_test | positives | predicted_risky_share | recall | precision |
| --- | --- | --- | --- | --- | --- |
| Metro | 634 | 67 | 0.1167 | 0.4478 | 0.4054 |
| Tier-2 | 166 | 18 | 0.1988 | 0.5556 | 0.3030 |

### Absolute Group Gaps (`|Metro - Tier-2|`)
| risky_share_gap | recall_gap | precision_gap |
| --- | --- | --- |
| 0.0821 | 0.1078 | 0.1024 |

- **Interpretation & caveat**: Tier-2 has only `18` positive test orders out of `166`, so these gaps are indicative only (one or two orders shift recall/precision noticeably). We consider the `0.0821` selection-rate gap acceptable because it reflects the underlying higher Tier-2 refund prevalence (`13.10%` vs `10.05%` in Metro due to longer Tier-2 delivery delays), and treat the `0.1078` recall gap and `0.1024` precision gap as indicative rather than conclusive at this small Tier-2 positive count; if either equalized-odds gap persists on larger Tier-2 samples and is judged unacceptable, one concrete mitigation is group-specific probability threshold calibration (or equalized-odds post-processing) on validation data so Tier-2 and Metro achieve matched recall.
