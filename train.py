"""Train Shift Handover AI with an imbalance- and overfitting-aware protocol.

Protocol (fixed before looking at the test split):
  * 30,000 synthetic shifts (seed 42), stratified 70/15/15 train/val/test.
  * Candidates are regularized models only. Class imbalance (~64/36) is
    handled with balanced or sqrt-balanced sample weights — never by
    resampling the test set, which keeps the natural prevalence.
  * Selection on validation by macro-F1 (not raw accuracy, which rewards
    ignoring the minority "incomplete handover" class).
  * Winner refit on train+validation; test split evaluated exactly once.
  * Train-vs-test gap and 5-fold CV on train+validation are reported so
    overfitting is visible, not hidden.
  * Lateness interval: conformal half-width from validation residuals.
  * Export is plain JSON (coefficients / XGBoost JSON), no pickle.

Run:  python train.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from shift_handover import CLASS_TARGET, REG_TARGET, engineer, generate_synthetic

ROOT = Path(__file__).resolve().parent
SEED = 42


def balanced_weights(y: np.ndarray, power: float = 1.0) -> np.ndarray:
    """Class weights w_c = (n / (2*n_c)) ** power. power=1 fully balanced,
    power=0.5 is the sqrt-balanced compromise between raw accuracy and
    minority recall, power=0 is unweighted."""
    n = len(y)
    w = np.where(y == 1, n / (2 * y.sum()), n / (2 * (n - y.sum())))
    return w ** power


def clf_metrics(y, p) -> dict:
    pred = (p >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
        "f1_macro": round(float(f1_score(y, pred, average="macro")), 4),
        "f1_complete": round(float(f1_score(y, pred)), 4),
        "recall_complete": round(float(recall_score(y, pred)), 4),
        "recall_incomplete": round(float(recall_score(y, pred, pos_label=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }


def classifier_candidates():
    """(name, estimator, weight_power or None). All regularized/shallow."""
    return [
        ("Logistic Regression (unweighted)",
         make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), 0.0),
        ("Logistic Regression (balanced)",
         make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), 1.0),
        ("Logistic Regression (sqrt-balanced)",
         make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), 0.5),
        ("Logistic Regression (power-0.75 balanced, calibrated)",
         CalibratedClassifierCV(
             make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
             method="sigmoid", cv=5), 0.75),
        ("Logistic Regression (sqrt-balanced, calibrated)",
         CalibratedClassifierCV(
             make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
             method="sigmoid", cv=5), 0.5),
        ("XGBoost depth2 (balanced)",
         XGBClassifier(n_estimators=600, max_depth=2, learning_rate=0.03,
                       subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
                       min_child_weight=5, eval_metric="logloss",
                       random_state=SEED), 1.0),
        ("XGBoost depth2 (sqrt-balanced)",
         XGBClassifier(n_estimators=600, max_depth=2, learning_rate=0.03,
                       subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
                       min_child_weight=5, eval_metric="logloss",
                       random_state=SEED), 0.5),
        ("HistGradientBoosting depth3 (balanced)",
         HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                        max_iter=300, min_samples_leaf=40,
                                        l2_regularization=1.0,
                                        random_state=SEED), 1.0),
        ("MLP 64-32 alpha=1 (unweighted)",
         make_pipeline(StandardScaler(),
                       MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.0,
                                     max_iter=500, early_stopping=True,
                                     random_state=SEED)), 0.0),
    ]


def fit_clf(est, X, y, power):
    if power:
        w = balanced_weights(y, power)
        if isinstance(est, CalibratedClassifierCV):
            est.fit(X, y, sample_weight=w)
        elif hasattr(est, "named_steps"):
            step = list(est.named_steps)[-1]
            est.fit(X, y, **{f"{step}__sample_weight": w})
        else:
            est.fit(X, y, sample_weight=w)
    else:
        est.fit(X, y)
    return est


def regressor_candidates():
    return [
        ("Ridge", make_pipeline(StandardScaler(), Ridge(alpha=10.0))),
        ("Huber", make_pipeline(StandardScaler(),
                                HuberRegressor(alpha=1.0, max_iter=500))),
        ("XGBoostRegressor depth3",
         XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.04,
                      subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
                      random_state=SEED)),
    ]


def export_classifier(name, est) -> dict:
    if isinstance(est, CalibratedClassifierCV):
        members = []
        for cc in est.calibrated_classifiers_:
            scaler = cc.estimator.named_steps["standardscaler"]
            lr = cc.estimator.named_steps["logisticregression"]
            cal = cc.calibrators[0]
            members.append({
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
                "coef": lr.coef_[0].tolist(),
                "intercept": float(lr.intercept_[0]),
                "platt_a": float(cal.a_), "platt_b": float(cal.b_),
            })
        return {"type": "logistic_calibrated_ensemble", "members": members}
    if "Logistic" in name:
        scaler, lr = est.named_steps["standardscaler"], est.named_steps["logisticregression"]
        return {"type": "logistic", "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
                "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
    if "MLP" in name:
        scaler, mlp = est.named_steps["standardscaler"], est.named_steps["mlpclassifier"]
        return {"type": "mlp", "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
                "layers": [{"weights": w.tolist(), "bias": b.tolist()}
                           for w, b in zip(mlp.coefs_, mlp.intercepts_)]}
    if "XGBoost" in name:
        est.save_model(str(ROOT / "models" / "classifier_xgboost.json"))
        return {"type": "xgboost", "file": "classifier_xgboost.json"}
    raise ValueError(f"No JSON export for {name}; restrict candidates to exportable models")


def export_regressor(name, est) -> dict:
    if name in ("Ridge", "Huber"):
        scaler = est.named_steps["standardscaler"]
        reg = est.steps[-1][1]
        return {"type": "linear", "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
                "coef": reg.coef_.tolist(), "intercept": float(reg.intercept_)}
    if "XGBoost" in name:
        est.save_model(str(ROOT / "models" / "regressor_xgboost.json"))
        return {"type": "xgboost", "file": "regressor_xgboost.json"}
    raise ValueError(f"No JSON export for {name}")


def main():
    data = generate_synthetic(30000, seed=SEED)
    (ROOT / "data").mkdir(exist_ok=True)
    data.to_csv(ROOT / "data" / "shift_handover_synthetic.csv", index=False)

    train, hold = train_test_split(data, test_size=0.30, random_state=SEED,
                                   stratify=data[CLASS_TARGET])
    val, test = train_test_split(hold, test_size=0.50, random_state=SEED,
                                 stratify=hold[CLASS_TARGET])
    Xtr, Xva, Xte = engineer(train), engineer(val), engineer(test)
    ytr, yva, yte = (train[CLASS_TARGET].values, val[CLASS_TARGET].values,
                     test[CLASS_TARGET].values)
    print(f"train={len(train)} val={len(val)} test={len(test)} "
          f"complete_rate train={ytr.mean():.3f} val={yva.mean():.3f} test={yte.mean():.3f}")

    # ---- classification: select on validation macro-F1
    val_results, fitted = {}, {}
    for name, est, power in classifier_candidates():
        if "HistGradient" in name:
            continue  # explored in experiments; no plain-JSON export
        fit_clf(est, Xtr, ytr, power)
        val_results[name] = clf_metrics(yva, est.predict_proba(Xva)[:, 1])
        fitted[name] = (est, power)
        print(name, val_results[name])
    # Accuracy floor: Ahmed asked for higher accuracy AND no imbalance.
    # Fully-balanced weights maximise minority recall but sacrifice raw
    # accuracy; unweighted does the reverse. Among candidates keeping
    # validation accuracy >= 0.69, pick the best macro-F1.
    eligible = [k for k, v in val_results.items() if v["accuracy"] >= 0.69]
    selected = max(eligible or list(val_results),
                   key=lambda k: (val_results[k]["f1_macro"],
                                  val_results[k]["balanced_accuracy"]))
    print("selected classifier:", selected)

    # ---- regression: select on validation MAE
    reg_results, reg_fitted = {}, {}
    for name, est in regressor_candidates():
        est.fit(Xtr, train[REG_TARGET].values)
        pred = np.maximum(0, est.predict(Xva))
        reg_results[name] = {"mae_min": round(float(mean_absolute_error(
            val[REG_TARGET], pred)), 3)}
        reg_fitted[name] = est
        print(name, reg_results[name])
    selected_reg = min(reg_results, key=lambda k: reg_results[k]["mae_min"])
    print("selected regressor:", selected_reg)

    # conformal half-width from validation residuals (train-only model)
    val_pred = np.maximum(0, reg_fitted[selected_reg].predict(Xva))
    half_width = float(np.quantile(np.abs(val[REG_TARGET].values - val_pred), 0.80))

    # ---- refit winners on train+validation, evaluate test once
    both = pd.concat([train, val], ignore_index=True)
    Xboth, yboth = engineer(both), both[CLASS_TARGET].values
    _, power = fitted[selected]
    final_clf = dict((n, e) for n, e, _ in classifier_candidates())[selected]
    fit_clf(final_clf, Xboth, yboth, power)
    final_reg = dict(regressor_candidates())[selected_reg]
    final_reg.fit(Xboth, both[REG_TARGET].values)

    p_test = final_clf.predict_proba(Xte)[:, 1]
    p_train = final_clf.predict_proba(Xboth)[:, 1]
    test_clf = clf_metrics(yte, p_test)
    train_clf = clf_metrics(yboth, p_train)

    # 5-fold CV balanced accuracy on train+val (overfitting check)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv_est = dict((n, e) for n, e, _ in classifier_candidates())[selected]
    # cross_val_score cannot pass per-fold weights easily; weights are
    # near-constant across folds, so pass full-data weights.
    fit_params = {}
    if power:
        w = balanced_weights(yboth, power)
        if hasattr(cv_est, "named_steps"):
            step = list(cv_est.named_steps)[-1]
            fit_params = {f"{step}__sample_weight": w}
        else:
            fit_params = {"sample_weight": w}  # incl. CalibratedClassifierCV
    cv_scores = cross_val_score(cv_est, Xboth, yboth, cv=cv,
                                scoring="balanced_accuracy", params=fit_params)

    lat_pred = np.maximum(0, final_reg.predict(Xte))
    lat_test = {
        "mae_min": round(float(mean_absolute_error(test[REG_TARGET], lat_pred)), 3),
        "rmse_min": round(float(np.sqrt(mean_squared_error(test[REG_TARGET], lat_pred))), 3),
        "r2": round(float(r2_score(test[REG_TARGET], lat_pred)), 4),
    }
    coverage = float(np.mean(np.abs(test[REG_TARGET].values - lat_pred) <= half_width))

    metrics = {
        "data": {"rows": int(len(data)), "synthetic": True,
                 "complete_rate": round(float(data[CLASS_TARGET].mean()), 4),
                 "mean_lateness_min": round(float(data[REG_TARGET].mean()), 2),
                 "split": "stratified 70/15/15 train/validation/test, seed 42; "
                          "winner refit on train+validation, test used once"},
        "classification": {
            "selection_rule": "highest validation macro-F1 among candidates with validation accuracy >= 0.69 (accuracy floor), tie-break balanced accuracy",
            "validation": val_results,
            "selected": selected,
            "train_plus_val": train_clf,
            "cv5_balanced_accuracy_mean": round(float(cv_scores.mean()), 4),
            "cv5_balanced_accuracy_std": round(float(cv_scores.std()), 4),
            "test": test_clf,
            "majority_baseline_test_accuracy": round(
                float(max(yte.mean(), 1 - yte.mean())), 4),
        },
        "regression": {
            "validation": reg_results,
            "selected": selected_reg,
            "test": lat_test,
            "median_baseline_test_mae_min": round(float(mean_absolute_error(
                test[REG_TARGET],
                np.full(len(test), both[REG_TARGET].median()))), 3),
        },
        "lateness_interval_80pct": {
            "half_width_min": round(half_width, 2),
            "test_coverage": round(coverage, 4),
        },
        "note": "Synthetic data: metrics measure learning the simulation, "
                "not real company performance. Raw accuracy has a hard "
                "ceiling here (unobserved noise in the simulator); balanced "
                "accuracy / macro-F1 / minority recall are the honest "
                "headline metrics under class imbalance.",
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2))

    (ROOT / "models").mkdir(exist_ok=True)
    spec = {
        "feature_names": list(Xboth.columns),
        "classifier": export_classifier(selected, final_clf),
        "classifier_name": selected,
        "regressor": export_regressor(selected_reg, final_reg),
        "regressor_name": selected_reg,
        "interval_half_width_min": round(half_width, 3),
    }
    (ROOT / "models" / "model.json").write_text(json.dumps(spec))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
