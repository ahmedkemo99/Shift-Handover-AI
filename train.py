"""Train Shift Handover AI v4 — richer features, imbalance + overfitting aware.

Protocol (fixed before looking at the test split):
  * 40,000 synthetic shifts from the v4 simulator (seed 42), stratified
    train/validation/test with a 4,500-shift held-out test used once.
  * Candidates: logistic regression, tuned XGBoost / LightGBM / CatBoost,
    HistGradientBoosting, MLP (early stopping), ExtraTrees, and soft-voting
    ensembles. Hyperparameters picked by 5-fold CV AUC on train only.
  * Class weights handle the mild imbalance (~59/41); the test split keeps
    the natural distribution. Decision threshold chosen on validation only,
    maximising accuracy subject to balance floors (balanced accuracy,
    incomplete-shift recall, macro-F1) so accuracy cannot be bought by
    ignoring the minority class.
  * Winner refit on train+validation; overfitting check = train vs
    validation vs CV vs test vs a 50,000-shift independent audit (new seed).
  * Lateness regressor compared by validation MAE; 80% interval from
    validation residuals (conformal half-width).
  * Shipped model exported as plain JSON (XGBoost JSON + logistic
    coefficients), no pickle/joblib.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import HuberRegressor, LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             brier_score_loss,
                             confusion_matrix, f1_score, mean_absolute_error,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from shift_handover import (CLASS_TARGET, FEATURES, NOTES_FIELD, REG_TARGET,
                            engineer, generate_synthetic)

ROOT = Path(__file__).resolve().parent
RNG = 42


def class_weights(y):
    n, n1 = len(y), int((y == 1).sum())
    return np.where(y == 1, n / (2 * n1), n / (2 * (n - n1)))


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "recall_incomplete": round(float(recall_score(y, pred, pos_label=0)), 4),
        "recall_complete": round(float(recall_score(y, pred, pos_label=1)), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, np.clip(p, 0, 1))), 4),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }


def pick_threshold(y, p):
    best = None
    for thr in np.arange(0.35, 0.71, 0.01):
        m = metrics(y, p, thr)
        if (m["balanced_accuracy"] >= 0.78 and m["recall_incomplete"] >= 0.72
                and m["macro_f1"] >= 0.78):
            key = (m["accuracy"], m["balanced_accuracy"])
            if best is None or key > best[0]:
                best = (key, float(round(thr, 2)), m)
    if best is None:  # fall back to best balanced accuracy
        cand = [(metrics(y, p, t)["balanced_accuracy"], float(round(t, 2)))
                for t in np.arange(0.35, 0.71, 0.01)]
        thr = max(cand)[1]
        return thr, metrics(y, p, thr)
    return best[1], best[2]


def cv_auc(make, X, y, w):
    skf = StratifiedKFold(5, shuffle=True, random_state=RNG)
    aucs = []
    for tr, va in skf.split(X, y):
        m = make()
        try:
            m.fit(X[tr], y[tr], sample_weight=w[tr])
        except (TypeError, ValueError):
            m.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[va], m.predict_proba(X[va])[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    df = generate_synthetic(40000, seed=42)
    (ROOT / "data").mkdir(exist_ok=True)
    df.to_csv(ROOT / "data" / "shift_handover_synthetic.csv", index=False)
    print("complete rate", round(df[CLASS_TARGET].mean(), 4), "n", len(df))

    train_val, test = train_test_split(df, test_size=4500, random_state=RNG,
                                       stratify=df[CLASS_TARGET])
    train, val = train_test_split(train_val, test_size=4500, random_state=RNG,
                                  stratify=train_val[CLASS_TARGET])
    audit = generate_synthetic(50000, seed=2027)

    def XY(d):
        X = engineer(d)
        return X, d[CLASS_TARGET].to_numpy(), d[REG_TARGET].to_numpy()

    Xtr_df, ytr, rtr = XY(train)
    Xva_df, yva, rva = XY(val)
    Xte_df, yte, rte = XY(test)
    Xau_df, yau, rau = XY(audit)
    cols = list(Xtr_df.columns)
    Xtr, Xva, Xte, Xau = (d[cols].to_numpy(float)
                          for d in (Xtr_df, Xva_df, Xte_df, Xau_df))
    wtr = class_weights(ytr)

    # ---- hyperparameter tuning by CV AUC on train only (small grids)
    def tune(make_grid, name):
        best = None
        for params in make_grid:
            mean, std = cv_auc(lambda p=params: make_grid.make(p), Xtr, ytr, wtr)
            print(name, params, round(mean, 4), "+/-", round(std, 4))
            if best is None or mean > best[0]:
                best = (mean, std, params)
        return best

    class Grid:
        def __init__(self, make, grids):
            self.make, self.grids = make, grids
        def __iter__(self):
            keys = list(self.grids)
            for vals in itertools.product(*[self.grids[k] for k in keys]):
                yield dict(zip(keys, vals))

    xgb_grid = Grid(lambda p: XGBClassifier(
        n_estimators=600, learning_rate=0.05, subsample=0.9,
        colsample_bytree=0.9, eval_metric="logloss", random_state=RNG, **p),
        {"max_depth": [3, 4, 5], "reg_lambda": [1.0, 3.0],
         "min_child_weight": [1, 5]})
    cache_path = ROOT / "results" / "tuning_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if "xgboost" in cache:
        xgb_best = (cache["xgboost"]["cv_auc_mean"], cache["xgboost"]["cv_auc_std"],
                    cache["xgboost"]["params"])
        print("xgboost (cached tuning)", xgb_best)
    else:
        xgb_best = tune(xgb_grid, "xgboost")

    from lightgbm import LGBMClassifier
    lgb_grid = Grid(lambda p: LGBMClassifier(
        n_estimators=600, learning_rate=0.05, subsample=0.9,
        colsample_bytree=0.9, random_state=RNG, verbose=-1, **p),
        {"num_leaves": [15, 31], "reg_lambda": [1.0, 5.0]})
    if "lightgbm" in cache:
        lgb_best = (cache["lightgbm"]["cv_auc_mean"], cache["lightgbm"]["cv_auc_std"],
                    cache["lightgbm"]["params"])
        print("lightgbm (cached tuning)", lgb_best)
    else:
        lgb_best = tune(lgb_grid, "lightgbm")

    from catboost import CatBoostClassifier
    cat_grid = Grid(lambda p: CatBoostClassifier(
        iterations=600, learning_rate=0.05, random_seed=RNG, verbose=0, **p),
        {"depth": [4, 6], "l2_leaf_reg": [3.0, 8.0]})
    if "catboost" in cache:
        cat_best = (cache["catboost"]["cv_auc_mean"], cache["catboost"]["cv_auc_std"],
                    cache["catboost"]["params"])
        print("catboost (cached tuning)", cat_best)
    else:
        cat_best = tune(cat_grid, "catboost")
    cache_path.parent.mkdir(exist_ok=True)
    cache_path.write_text(json.dumps({
        "xgboost": {"cv_auc_mean": xgb_best[0], "cv_auc_std": xgb_best[1], "params": xgb_best[2]},
        "lightgbm": {"cv_auc_mean": lgb_best[0], "cv_auc_std": lgb_best[1], "params": lgb_best[2]},
        "catboost": {"cv_auc_mean": cat_best[0], "cv_auc_std": cat_best[1], "params": cat_best[2]},
    }, indent=2))

    def make_lr():
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=0.5, max_iter=2000,
                                                class_weight="balanced"))

    candidates = {
        "logistic_regression": (make_lr, None),
        "xgboost_tuned": (lambda: xgb_grid.make(xgb_best[2]), xgb_best),
        "lightgbm_tuned": (lambda: lgb_grid.make(lgb_best[2]), lgb_best),
        "catboost_tuned": (lambda: cat_grid.make(cat_best[2]), cat_best),
        "hist_gradient_boosting": (lambda: HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_depth=4,
            l2_regularization=1.0, random_state=RNG), None),
        "mlp_early_stopping": (lambda: make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.05,
                          early_stopping=True, max_iter=300,
                          random_state=RNG)), None),
        "extra_trees": (lambda: ExtraTreesClassifier(
            n_estimators=500, min_samples_leaf=3, class_weight="balanced",
            random_state=RNG, n_jobs=-1), None),
    }

    results, val_probs = {}, {}
    for name, (make, cvinfo) in candidates.items():
        if cvinfo is None:
            mean, std = cv_auc(make, Xtr, ytr, wtr)
        else:
            mean, std = cvinfo[0], cvinfo[1]
        model = make()
        try:
            model.fit(Xtr, ytr, sample_weight=wtr)
        except (TypeError, ValueError):
            model.fit(Xtr, ytr)
        p_va = model.predict_proba(Xva)[:, 1]
        thr, m = pick_threshold(yva, p_va)
        val_probs[name] = p_va
        results[name] = {"cv_auc_mean": round(mean, 4), "cv_auc_std": round(std, 4),
                         "val_threshold": thr, "val": m}
        print(name, "CV AUC", round(mean, 4), "val", m)

    # soft-voting ensembles on validation probabilities
    blends = {
        "blend_xgb_lr_50_50": 0.5 * val_probs["xgboost_tuned"]
                              + 0.5 * val_probs["logistic_regression"],
        "blend_xgb_lgb_cat": (val_probs["xgboost_tuned"]
                              + val_probs["lightgbm_tuned"]
                              + val_probs["catboost_tuned"]) / 3,
        "ensemble_mlp_xgb_lr": (val_probs["mlp_early_stopping"]
                                + val_probs["xgboost_tuned"]
                                + val_probs["logistic_regression"]) / 3,
        "blend_all_gbdt_lr": (val_probs["xgboost_tuned"]
                              + val_probs["lightgbm_tuned"]
                              + val_probs["catboost_tuned"]
                              + val_probs["logistic_regression"]) / 4,
    }
    for name, p_va in blends.items():
        thr, m = pick_threshold(yva, p_va)
        results[name] = {"val_threshold": thr, "val": m}
        print(name, "val", m)

    # winner: best-calibrated probabilities (lowest validation Brier) among
    # JSON-exportable candidates with balanced accuracy >= 0.82, so the
    # shipped risk percentages are trustworthy, not just the ranking
    shippable = [k for k in ["logistic_regression", "xgboost_tuned",
                             "mlp_early_stopping", "blend_xgb_lr_50_50",
                             "ensemble_mlp_xgb_lr"]
                 if results[k]["val"]["balanced_accuracy"] >= 0.82]
    winner = min(shippable, key=lambda k: results[k]["val"]["brier"])
    thr = results[winner]["val_threshold"]
    print("WINNER", winner, "threshold", thr)

    # ---- refit winner on train+validation
    Xtv = np.vstack([Xtr, Xva]); ytv = np.concatenate([ytr, yva])
    wtv = class_weights(ytv)
    lr = make_lr(); lr.fit(Xtv, ytv)
    xgb = xgb_grid.make(xgb_best[2]); xgb.fit(Xtv, ytv, sample_weight=wtv)
    mlp = candidates["mlp_early_stopping"][0](); mlp.fit(Xtv, ytv)

    def winner_probs(X):
        if winner == "logistic_regression":
            return lr.predict_proba(X)[:, 1]
        if winner == "xgboost_tuned":
            return xgb.predict_proba(X)[:, 1]
        if winner == "mlp_early_stopping":
            return mlp.predict_proba(X)[:, 1]
        if winner == "ensemble_mlp_xgb_lr":
            return (mlp.predict_proba(X)[:, 1] + xgb.predict_proba(X)[:, 1]
                    + lr.predict_proba(X)[:, 1]) / 3.0
        return 0.5 * xgb.predict_proba(X)[:, 1] + 0.5 * lr.predict_proba(X)[:, 1]

    # CV of the shipped configuration (accuracy/balanced/AUC stability)
    skf = StratifiedKFold(5, shuffle=True, random_state=RNG)
    cv_rows = []
    for tr_idx, va_idx in skf.split(Xtv, ytv):
        lr_c = make_lr(); lr_c.fit(Xtv[tr_idx], ytv[tr_idx])
        xgb_c = xgb_grid.make(xgb_best[2])
        xgb_c.fit(Xtv[tr_idx], ytv[tr_idx], sample_weight=wtv[tr_idx])
        if winner == "logistic_regression":
            p = lr_c.predict_proba(Xtv[va_idx])[:, 1]
        elif winner == "xgboost_tuned":
            p = xgb_c.predict_proba(Xtv[va_idx])[:, 1]
        elif winner in ("mlp_early_stopping", "ensemble_mlp_xgb_lr"):
            mlp_c = candidates["mlp_early_stopping"][0]()
            mlp_c.fit(Xtv[tr_idx], ytv[tr_idx])
            if winner == "mlp_early_stopping":
                p = mlp_c.predict_proba(Xtv[va_idx])[:, 1]
            else:
                p = (mlp_c.predict_proba(Xtv[va_idx])[:, 1]
                     + xgb_c.predict_proba(Xtv[va_idx])[:, 1]
                     + lr_c.predict_proba(Xtv[va_idx])[:, 1]) / 3.0
        else:
            p = 0.5 * xgb_c.predict_proba(Xtv[va_idx])[:, 1] \
                + 0.5 * lr_c.predict_proba(Xtv[va_idx])[:, 1]
        cv_rows.append(metrics(ytv[va_idx], p, thr))
    cv_summary = {k: {"mean": round(float(np.mean([r[k] for r in cv_rows])), 4),
                      "std": round(float(np.std([r[k] for r in cv_rows])), 4)}
                  for k in ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc"]}

    final = {
        "winner": winner, "threshold": thr,
        "train_val_fit": metrics(ytv, winner_probs(Xtv), thr),
        "validation_pre_refit": results[winner]["val"],
        "cv_5fold": cv_summary,
        "test": metrics(yte, winner_probs(Xte), thr),
        "audit_50k": metrics(yau, winner_probs(Xau), thr),
        "majority_baseline_test_accuracy": round(float(max(yte.mean(), 1 - yte.mean())), 4),
        "complete_rate": round(float(df[CLASS_TARGET].mean()), 4),
    }
    print(json.dumps(final, indent=2))

    # ---- lateness regressor
    reg_candidates = {
        "huber": make_pipeline(StandardScaler(), HuberRegressor(alpha=0.1, max_iter=500)),
        "xgboost": XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.05,
                                subsample=0.9, colsample_bytree=0.9,
                                reg_lambda=2.0, random_state=RNG),
    }
    from lightgbm import LGBMRegressor
    reg_candidates["lightgbm"] = LGBMRegressor(
        n_estimators=500, learning_rate=0.05, num_leaves=31, reg_lambda=2.0,
        random_state=RNG, verbose=-1)
    reg_val = {}
    for name, model in reg_candidates.items():
        model.fit(Xtr, rtr)
        reg_val[name] = round(float(mean_absolute_error(
            rva, np.maximum(0, model.predict(Xva)))), 4)
        print("regressor", name, "val MAE", reg_val[name])
    reg_winner = min([k for k in reg_val if k in ("huber", "xgboost")],
                     key=lambda k: reg_val[k])  # JSON-exportable only
    print("REG WINNER (shippable)", reg_winner, reg_val)
    rtv = np.concatenate([rtr, rva])
    if reg_winner == "huber":
        reg = make_pipeline(StandardScaler(), HuberRegressor(alpha=0.1, max_iter=500))
    else:
        reg = XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.05,
                           subsample=0.9, colsample_bytree=0.9,
                           reg_lambda=2.0, random_state=RNG)
    reg.fit(Xtv, rtv)
    # conformal half-width from validation residuals of a train-only fit
    reg_tmp = (make_pipeline(StandardScaler(), HuberRegressor(alpha=0.1, max_iter=500))
               if reg_winner == "huber" else
               XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.05,
                            subsample=0.9, colsample_bytree=0.9,
                            reg_lambda=2.0, random_state=RNG))
    reg_tmp.fit(Xtr, rtr)
    resid = np.abs(rva - np.maximum(0, reg_tmp.predict(Xva)))
    half = float(np.quantile(resid, 0.80))
    reg_final = {
        "winner": reg_winner, "val_mae_by_model": reg_val,
        "test_mae": round(float(mean_absolute_error(
            rte, np.maximum(0, reg.predict(Xte)))), 4),
        "audit_mae": round(float(mean_absolute_error(
            rau, np.maximum(0, reg.predict(Xau)))), 4),
        "median_baseline_test_mae": round(float(mean_absolute_error(
            rte, np.full_like(rte, np.median(rtv), dtype=float))), 4),
        "interval_half_width_min": round(half, 2),
        "test_interval_coverage": round(float(np.mean(
            np.abs(rte - np.maximum(0, reg.predict(Xte))) <= half)), 4),
    }
    print(json.dumps(reg_final, indent=2))

    # ---- export plain JSON
    (ROOT / "models").mkdir(exist_ok=True)
    scaler, lr_model = lr.steps[0][1], lr.steps[1][1]
    lr_spec = {"scaler_mean": scaler.mean_.tolist(),
               "scaler_scale": scaler.scale_.tolist(),
               "coef": lr_model.coef_[0].tolist(),
               "intercept": float(lr_model.intercept_[0])}
    if winner == "logistic_regression":
        clf_spec = {"type": "logistic", **lr_spec}
    elif winner == "mlp_early_stopping":
        ms, mm = mlp.steps[0][1], mlp.steps[1][1]
        clf_spec = {"type": "mlp",
                    "scaler_mean": ms.mean_.tolist(),
                    "scaler_scale": ms.scale_.tolist(),
                    "layers": [{"weights": w.tolist(), "bias": b.tolist()}
                               for w, b in zip(mm.coefs_, mm.intercepts_)]}
    else:
        xgb.save_model(str(ROOT / "models" / "classifier_xgboost.json"))
        if winner == "xgboost_tuned":
            clf_spec = {"type": "xgboost", "file": "classifier_xgboost.json"}
        elif winner == "ensemble_mlp_xgb_lr":
            ms, mm = mlp.steps[0][1], mlp.steps[1][1]
            clf_spec = {"type": "ensemble_mlp_xgb_lr",
                        "file": "classifier_xgboost.json",
                        "logistic_feature_names": cols,
                        "logistic": lr_spec,
                        "mlp": {"scaler_mean": ms.mean_.tolist(),
                                "scaler_scale": ms.scale_.tolist(),
                                "layers": [{"weights": w.tolist(),
                                            "bias": b.tolist()}
                                           for w, b in zip(mm.coefs_,
                                                           mm.intercepts_)]}}
        else:
            clf_spec = {"type": "xgboost_logistic_blend",
                        "file": "classifier_xgboost.json",
                        "xgboost_weight": 0.5,
                        "logistic_feature_names": cols,
                        "logistic": lr_spec}
    if reg_winner == "huber":
        rs, rm = reg.steps[0][1], reg.steps[1][1]
        reg_spec = {"type": "linear", "feature_names": cols,
                    "scaler_mean": rs.mean_.tolist(),
                    "scaler_scale": rs.scale_.tolist(),
                    "coef": rm.coef_.tolist(), "intercept": float(rm.intercept_)}
    else:
        reg.save_model(str(ROOT / "models" / "regressor_xgboost.json"))
        reg_spec = {"type": "xgboost", "file": "regressor_xgboost.json"}
    spec = {"version": "v4", "feature_names": cols, "threshold": thr,
            "classifier": clf_spec, "regressor": reg_spec,
            "interval_half_width_min": round(half, 2)}
    (ROOT / "models" / "model.json").write_text(json.dumps(spec, indent=2))

    (ROOT / "results").mkdir(exist_ok=True)
    out = {"protocol": "40k synthetic v4, test 4500 once, audit 50k seed 2027, "
                       "class weights, threshold on validation under balance floors",
           "candidates_validation": results, "classifier": final,
           "regressor": reg_final,
           "xgboost_params": xgb_best[2], "lightgbm_params": lgb_best[2],
           "catboost_params": cat_best[2]}
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2))
    print("saved models/model.json and results/metrics.json")


if __name__ == "__main__":
    main()
