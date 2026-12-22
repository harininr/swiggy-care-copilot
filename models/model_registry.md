# Model Registry

| Version | File Name | Training Data File | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | LogisticRegression (untuned baseline) | default (`random_state=42`) | 0.7912 | 0.3429 | 2026-12-22 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | Tuned XGBoost (champion) | `{'clf__subsample': 1.0, 'clf__reg_lambda': 2.0, 'clf__n_estimators': 100, 'clf__min_child_weight': 10, 'clf__max_depth': 3, 'clf__learning_rate': 0.03, 'clf__colsample_bytree': 1.0}` (threshold=0.2) | 0.7829 | 0.3137 | 2026-12-22 |
