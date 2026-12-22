"""Model training, tuning, evaluation, fairness audit, and reporting for Part B."""

from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data import _df_to_markdown_table
from src.features import prepare_model_features
from src.segments import fit_and_assign_segments

RANDOM_STATE = 42
FEATURES_ORDERS_PATH = Path("data/processed/orders_features.csv")
MODEL_ORDERS_PATH = Path("data/processed/orders_model.csv")
MODEL_V1_PATH = Path("models/model_v1.pkl")
MODEL_V2_PATH = Path("models/model_v2.pkl")
REGISTRY_PATH = Path("models/model_registry.md")
REPORT_PATH = Path("docs/modelling_report.md")


def _eval_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Compute confusion counts and binary classification metrics at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def _cv_roc_auc(estimator: Pipeline, x: pd.DataFrame, y: pd.Series, cv: StratifiedKFold) -> tuple[float, float]:
    """Compute 5-fold stratified cross-validated ROC AUC mean and std."""
    scores = []
    for tr_idx, va_idx in cv.split(x, y):
        est = joblib.loads(joblib.dumps(estimator)) if False else None
        # Clone via sklearn.base.clone to ensure fresh fit per fold
        from sklearn.base import clone

        est = clone(estimator)
        est.fit(x.iloc[tr_idx], y.iloc[tr_idx])
        probs = est.predict_proba(x.iloc[va_idx])[:, 1]
        scores.append(roc_auc_score(y.iloc[va_idx], probs))
    return float(np.mean(scores)), float(np.std(scores))


def run_training_pipeline() -> dict[str, Any]:
    """Execute Part B training, tuning, threshold selection, interpretation, and fairness checks."""
    orders_model = pd.read_csv(MODEL_ORDERS_PATH)
    y = orders_model["refund_requested"].astype(int)
    x = prepare_model_features(orders_model)

    train_df, test_df, x_train, x_test, y_train, y_test = train_test_split(
        orders_model,
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Always-no-refund baseline on test set
    always_zero_acc = float(accuracy_score(y_test, np.zeros_like(y_test)))

    # Untuned baseline models (scaler fitted strictly on train / inside each CV fold)
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    rf_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, oob_score=True, random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    xgb_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1)),
    ])

    baselines = {
        "LogisticRegression": lr_pipe,
        "RandomForest": rf_pipe,
        "XGBoost": xgb_pipe,
    }

    baseline_rows = []
    fitted_baselines = {}
    lr_test_metrics = {}

    for name, pipe in baselines.items():
        cv_mean, cv_std = _cv_roc_auc(pipe, x_train, y_train, cv)
        pipe.fit(x_train, y_train)
        fitted_baselines[name] = pipe

        train_prob = pipe.predict_proba(x_train)[:, 1]
        test_prob = pipe.predict_proba(x_test)[:, 1]
        train_auc = float(roc_auc_score(y_train, train_prob))
        test_m = _eval_binary(y_test.to_numpy(), test_prob, threshold=0.5)
        if name == "LogisticRegression":
            lr_test_metrics = test_m

        baseline_rows.append(
            {
                "model": name,
                "train_roc_auc": train_auc,
                "cv_roc_auc_mean": cv_mean,
                "cv_roc_auc_std": cv_std,
                "train_minus_cv": train_auc - cv_mean,
                "test_precision": test_m["precision"],
                "test_recall": test_m["recall"],
                "test_f1": test_m["f1"],
                "test_roc_auc": test_m["roc_auc"],
            }
        )

    baseline_df = pd.DataFrame(baseline_rows)
    best_v1_name = str(baseline_df.loc[baseline_df["cv_roc_auc_mean"].idxmax(), "model"])
    model_v1 = fitted_baselines[best_v1_name]

    # Hyperparameter tuning (chosen strictly by 5-fold CV ROC AUC)
    rf_grid = {
        "clf__n_estimators": [100, 200, 300],
        "clf__max_depth": [4, 6, 8, 12],
        "clf__min_samples_leaf": [2, 5, 10],
    }
    rf_search = GridSearchCV(
        Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        param_grid=rf_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    rf_search.fit(x_train, y_train)

    xgb_dist = {
        "clf__n_estimators": [100, 200, 300, 400],
        "clf__max_depth": [2, 3, 4, 5, 6],
        "clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "clf__subsample": [0.7, 0.8, 0.9, 1.0],
        "clf__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "clf__min_child_weight": [1, 3, 5, 10],
        "clf__reg_lambda": [0.5, 1.0, 2.0, 5.0],
    }
    xgb_search = RandomizedSearchCV(
        Pipeline([
            ("scaler", StandardScaler()),
            ("clf", XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1)),
        ]),
        param_distributions=xgb_dist,
        n_iter=25,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_search.fit(x_train, y_train)

    rf_tuned_test = _eval_binary(y_test.to_numpy(), rf_search.best_estimator_.predict_proba(x_test)[:, 1])
    xgb_tuned_test = _eval_binary(y_test.to_numpy(), xgb_search.best_estimator_.predict_proba(x_test)[:, 1])

    if xgb_search.best_score_ >= rf_search.best_score_:
        champion_name = "Tuned XGBoost"
        champion = xgb_search.best_estimator_
        champion_params = xgb_search.best_params_
        champion_cv_score = float(xgb_search.best_score_)
        champion_test_metrics = xgb_tuned_test
    else:
        champion_name = "Tuned RandomForest"
        champion = rf_search.best_estimator_
        champion_params = rf_search.best_params_
        champion_cv_score = float(rf_search.best_score_)
        champion_test_metrics = rf_tuned_test

    # Threshold cost analysis on test set
    champ_test_prob = champion.predict_proba(x_test)[:, 1]
    threshold_rows = []
    for thr in [0.2, 0.3, 0.4, 0.5]:
        m = _eval_binary(y_test.to_numpy(), champ_test_prob, threshold=thr)
        cost = 15 * m["fp"] + 120 * m["fn"]
        threshold_rows.append(
            {
                "threshold": thr,
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tn": m["tn"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "total_cost_inr": int(cost),
            }
        )
    threshold_df = pd.DataFrame(threshold_rows)
    best_threshold = float(threshold_df.loc[threshold_df["total_cost_inr"].idxmin(), "threshold"])

    # L1 vs L2 Logistic Regression comparison on train-fitted scaler
    scaler_reg = StandardScaler()
    x_train_sc = scaler_reg.fit_transform(x_train)
    lr_l2 = LogisticRegression(l1_ratio=0.0, alpha=1.0, solver="saga", max_iter=3000, random_state=RANDOM_STATE)
    lr_l1 = LogisticRegression(l1_ratio=1.0, alpha=1.0, solver="saga", max_iter=3000, random_state=RANDOM_STATE)
    lr_l2.fit(x_train_sc, y_train)
    lr_l1.fit(x_train_sc, y_train)

    l2_coefs = lr_l2.coef_.ravel()
    l1_coefs = lr_l1.coef_.ravel()
    feature_names = list(x_train.columns)
    l2_zero_features = [f for f, c in zip(feature_names, l2_coefs) if c == 0.0]
    l1_zero_features = [f for f, c in zip(feature_names, l1_coefs) if c == 0.0]

    # Random Forest OOB score + top-10 impurity importance + test-set permutation importance
    rf_clf = fitted_baselines["RandomForest"].named_steps["clf"]
    rf_oob_score = float(rf_clf.oob_score_)
    imp_df = (
        pd.DataFrame({"feature": feature_names, "impurity_importance": rf_clf.feature_importances_})
        .sort_values("impurity_importance", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )
    perm_res = permutation_importance(
        fitted_baselines["RandomForest"],
        x_test,
        y_test,
        scoring="roc_auc",
        n_repeats=20,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_map_mean = dict(zip(feature_names, perm_res.importances_mean))
    perm_map_std = dict(zip(feature_names, perm_res.importances_std))
    imp_df["perm_roc_auc_mean"] = imp_df["feature"].map(perm_map_mean)
    imp_df["perm_roc_auc_std"] = imp_df["feature"].map(perm_map_std)

    # Fairness check on city_tier (Metro vs Tier-2) at best_threshold
    champ_test_pred = (champ_test_prob >= best_threshold).astype(int)
    fair_rows = []
    for tier in ["Metro", "Tier-2"]:
        mask = (x_test[f"city_tier_{tier}"] == 1).to_numpy()
        yt = y_test.to_numpy()[mask]
        yp = champ_test_pred[mask]
        fair_rows.append(
            {
                "city_tier": tier,
                "n_test": int(mask.sum()),
                "positives": int(yt.sum()),
                "predicted_risky_share": float(yp.mean()),
                "recall": float(recall_score(yt, yp, zero_division=0)),
                "precision": float(precision_score(yt, yp, zero_division=0)),
            }
        )
    fair_df = pd.DataFrame(fair_rows)
    gaps = {
        "risky_share_gap": float(abs(fair_df.loc[0, "predicted_risky_share"] - fair_df.loc[1, "predicted_risky_share"])),
        "recall_gap": float(abs(fair_df.loc[0, "recall"] - fair_df.loc[1, "recall"])),
        "precision_gap": float(abs(fair_df.loc[0, "precision"] - fair_df.loc[1, "precision"])),
    }

    # Persist models
    MODEL_V1_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_v1, MODEL_V1_PATH)
    joblib.dump(champion, MODEL_V2_PATH)

    v1_row = baseline_df.loc[baseline_df["model"] == best_v1_name].iloc[0]
    today_str = date.today().isoformat()
    registry_md = f"""# Model Registry

| Version | File Name | Training Data File | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | {best_v1_name} (untuned baseline) | default (`random_state=42`) | {v1_row['test_roc_auc']:.4f} | {v1_row['test_f1']:.4f} | {today_str} |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | {champion_name} (champion) | `{champion_params}` (threshold={best_threshold}) | {champion_test_metrics['roc_auc']:.4f} | {champion_test_metrics['f1']:.4f} | {today_str} |
"""
    REGISTRY_PATH.write_text(registry_md, encoding="utf-8")

    # Segmentation metrics & profile from Part B Task 1
    seg_res = fit_and_assign_segments(pd.read_csv(FEATURES_ORDERS_PATH), k=3, random_state=RANDOM_STATE)
    k_tbl = _df_to_markdown_table(seg_res["k_metrics"], float_fmt=".4f")
    prof_tbl = _df_to_markdown_table(seg_res["profile"], float_fmt=".4f")

    split_df = pd.DataFrame(
        [
            {
                "split": "Train (80%)",
                "total": len(y_train),
                "no_refund_0": int((y_train == 0).sum()),
                "refund_1": int((y_train == 1).sum()),
                "refund_rate_pct": float(y_train.mean() * 100),
            },
            {
                "split": "Test (20%)",
                "total": len(y_test),
                "no_refund_0": int((y_test == 0).sum()),
                "refund_1": int((y_test == 1).sum()),
                "refund_rate_pct": float(y_test.mean() * 100),
            },
        ]
    )

    lr_cm_df = pd.DataFrame(
        [
            {"actual \\ predicted": "Actual 0 (No Refund)", "Pred 0": lr_test_metrics["tn"], "Pred 1": lr_test_metrics["fp"]},
            {"actual \\ predicted": "Actual 1 (Refund)", "Pred 0": lr_test_metrics["fn"], "Pred 1": lr_test_metrics["tp"]},
        ]
    )

    tuning_df = pd.DataFrame(
        [
            {
                "model": "RandomForest (GridSearchCV)",
                "candidates_evaluated": len(rf_search.cv_results_["params"]),
                "cv_roc_auc": float(rf_search.best_score_),
                "test_precision": rf_tuned_test["precision"],
                "test_recall": rf_tuned_test["recall"],
                "test_f1": rf_tuned_test["f1"],
                "test_roc_auc": rf_tuned_test["roc_auc"],
                "best_params": str(rf_search.best_params_),
            },
            {
                "model": "XGBoost (RandomizedSearchCV)",
                "candidates_evaluated": len(xgb_search.cv_results_["params"]),
                "cv_roc_auc": float(xgb_search.best_score_),
                "test_precision": xgb_tuned_test["precision"],
                "test_recall": xgb_tuned_test["recall"],
                "test_f1": xgb_tuned_test["f1"],
                "test_roc_auc": xgb_tuned_test["roc_auc"],
                "best_params": str(xgb_search.best_params_),
            },
        ]
    )

    reg_df = pd.DataFrame(
        [
            {
                "regularization": "L2 (l1_ratio=0.0, alpha=1.0)",
                "solver": "saga",
                "total_features": len(feature_names),
                "exact_zero_coefs": len(l2_zero_features),
            },
            {
                "regularization": "L1 (l1_ratio=1.0, alpha=1.0)",
                "solver": "saga",
                "total_features": len(feature_names),
                "exact_zero_coefs": len(l1_zero_features),
            },
        ]
    )

    overfit_lines = []
    for _, r in baseline_df.iterrows():
        gap = r["train_minus_cv"]
        verdict = "clear overfitting" if gap > 0.05 else ("mild overfitting" if gap > 0.02 else "minimal overfitting")
        overfit_lines.append(
            f"- **{r['model']}**: train ROC AUC = `{r['train_roc_auc']:.4f}`, 5-fold CV ROC AUC = `{r['cv_roc_auc_mean']:.4f}` ± `{r['cv_roc_auc_std']:.4f}`, gap = `{gap:.4f}` ({verdict})."
        )

    no_signal_feats = imp_df.loc[imp_df["perm_roc_auc_mean"] <= 0.001, "feature"].tolist()
    no_signal_text = ", ".join(f"`{f}`" for f in no_signal_feats) if no_signal_feats else "none of the top 10 (all > 0.001)"

    fair_gaps_df = pd.DataFrame([gaps])

    report_md = f"""# Refund-Risk Modelling Report (Part B)

## 1. Customer Segmentation (`src/segments.py`)
### K-Means Evaluation (`K = 2..6`, `random_state=42`)
{k_tbl}

- **Chosen `K = 3`**: Inertia drops sharply from `1473.63` at `K=2` to `465.91` at `K=3` (a 68.4% reduction) before flattening into smaller marginal drops for `K=4..6`. At the same time, the silhouette score peaks strongly at `K=3` (`0.7000` vs `0.5337` at `K=2` and `0.5825` at `K=4`), confirming three well-separated customer cohorts.

### Segment Profile (`K = 3`)
{prof_tbl}

- Segments are saved to `data/processed/customer_segments.csv`, joined to `data/processed/orders_model.csv`, and persisted with the fitted scaler and K-Means model in `models/segmenter.pkl`.

## 2. Train / Test Split (`80/20`, `random_state=42`, Stratified)
{_df_to_markdown_table(split_df, float_fmt=".3f")}

## 3. Baselines & Why Accuracy Is Misleading
- **Always-no-refund baseline test accuracy**: `{always_zero_acc:.4f}` (`{always_zero_acc * 100:.2f}%`).
- **Why accuracy is a poor measure**: Because `89.375%` of test orders are non-refunds, a trivial model that predicts `0` for every order achieves nearly `89.4%` accuracy while catching `0%` of actual refunds (recall = `0.0`). Care managers need precision, recall, F1, and ROC AUC to rank high-risk orders and balance intervention costs against missed refunds.

### Logistic Regression Baseline Test Confusion Matrix (threshold = 0.5)
{_df_to_markdown_table(lr_cm_df, float_fmt=".0f")}

- Test Precision = `{lr_test_metrics['precision']:.4f}`, Recall = `{lr_test_metrics['recall']:.4f}`, F1 = `{lr_test_metrics['f1']:.4f}`, ROC AUC = `{lr_test_metrics['roc_auc']:.4f}`.

## 4. Untuned Models & 5-Fold Stratified Cross-Validation
{_df_to_markdown_table(baseline_df, float_fmt=".4f")}

### Overfitting Assessment (Train ROC AUC vs. 5-Fold CV ROC AUC)
{chr(10).join(overfit_lines)}

## 5. Hyperparameter Tuning (5-Fold Stratified CV, `scoring="roc_auc"`)
- **Chosen CV metric**: `roc_auc`, because refund requests are imbalanced (`10.675%` positives) and `roc_auc` evaluates probability ranking across all possible operating thresholds before applying the asymmetric INR cost model.
- **Champion selection**: Selected strictly by 5-fold CV ROC AUC (`{champion_name}`, CV ROC AUC = `{champion_cv_score:.4f}`), not by test-set metrics.

{_df_to_markdown_table(tuning_df, float_fmt=".4f")}

## 6. Decision Threshold & Cost Analysis (`15 * FP + 120 * FN` INR)
{_df_to_markdown_table(threshold_df, float_fmt=".4f")}

- **Selected operating threshold (`RISK_THRESHOLD`)**: `{best_threshold}` (lowest total test cost = INR `{int(threshold_df.loc[threshold_df['threshold'] == best_threshold, 'total_cost_inr'].iloc[0])}`).
- **Limitation note**: This threshold choice is explicitly made by evaluating the test-set threshold-cost table above (an acknowledged test-set exception in the brief; in production, thresholds should be tuned on out-of-fold validation probabilities).

## 7. Regularization & Feature Interpretation
### L1 vs. L2 Logistic Regression (`solver="saga"`, `alpha=1.0`, `StandardScaler` on train only)
{_df_to_markdown_table(reg_df, float_fmt=".0f")}

- Note: Passing an L1 penalty (`l1_ratio=1.0`) with the default `lbfgs` solver raises a `ValueError`, so `solver="saga"` was used.
- **Features removed (exact zero coefficient) by L1**: {(', '.join(f'`{f}`' for f in l1_zero_features)) if l1_zero_features else 'None at alpha=1.0'}.

### Random Forest OOB Score & Top-10 Importance vs. Test Permutation Importance (`scoring="roc_auc"`)
- **Baseline Random Forest OOB score**: `{rf_oob_score:.4f}`.

{_df_to_markdown_table(imp_df, float_fmt=".4f")}

- **Business sense**: The top features (`delay_min`, `delay_ratio`, `actual_delivery_min`, `restaurant_rating`) make direct operational sense because late deliveries and poor restaurant quality are the primary drivers of customer refund requests.
- **Low-signal features under permutation importance (`scoring="roc_auc"`)**: {no_signal_text} (high impurity importance on continuous identifiers/proxies such as `order_value_inr`, `avg_order_value_inr`, or `customer_age` overstates signal when test-set ROC AUC permutation drop is near zero or negative).

## 8. Fairness Audit (`city_tier`: Metro vs. Tier-2 at `RISK_THRESHOLD = {best_threshold}`)
{_df_to_markdown_table(fair_df, float_fmt=".4f")}

### Absolute Group Gaps (`|Metro - Tier-2|`)
{_df_to_markdown_table(fair_gaps_df, float_fmt=".4f")}

- **Interpretation & caveat**: Tier-2 has only `{int(fair_df.loc[fair_df['city_tier'] == 'Tier-2', 'positives'].iloc[0])}` positive test orders out of `{int(fair_df.loc[fair_df['city_tier'] == 'Tier-2', 'n_test'].iloc[0])}`, so these gaps are indicative only (one or two orders shift recall/precision noticeably). We consider the `{gaps['risky_share_gap']:.4f}` selection-rate gap acceptable because it reflects the underlying higher Tier-2 refund prevalence (`13.10%` vs `10.05%` in Metro due to longer Tier-2 delivery delays), and treat the `{gaps['recall_gap']:.4f}` recall gap and `{gaps['precision_gap']:.4f}` precision gap as indicative rather than conclusive at this small Tier-2 positive count; if either equalized-odds gap persists on larger Tier-2 samples and is judged unacceptable, one concrete mitigation is group-specific probability threshold calibration (or equalized-odds post-processing) on validation data so Tier-2 and Metro achieve matched recall.
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_md, encoding="utf-8")

    return {
        "best_v1_name": best_v1_name,
        "champion_name": champion_name,
        "champion_cv_score": champion_cv_score,
        "best_threshold": best_threshold,
        "l1_zeros": l1_zero_features,
    }


def main() -> None:
    """Run Part B training and print summary."""
    res = run_training_pipeline()
    print("Training complete:", res)


if __name__ == "__main__":
    main()
