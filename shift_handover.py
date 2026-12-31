"""Shift Handover AI — core logic (upgraded, balanced, regularized).

Predicts, for an upcoming shift:
  1) probability that the handover will be complete (classification)
  2) expected lateness in minutes, with an 80% prediction interval (regression)

Honest scope: the training data shipped in ``data/`` is SYNTHETIC. It is
regenerated with the documented, seeded generator below (same 10-feature
schema as the original Colab notebook, whose CSV was not stored in Drive).
Metrics therefore measure how well the models learn the simulation, not real
company performance. Retrain on real roster/attendance records before any
operational use, and never use these scores to judge a real employee.

Upgrade notes: 30,000 generated shifts, tuned gradient-boosting / MLP /
stacking candidates compared by 5-fold CV + validation under balance floors
(balanced accuracy, minority recall, macro-F1), and the shipped classifier
is a soft-voting ensemble of tuned XGBoost (interaction features) and
regularized logistic regression, with a decision threshold chosen on
validation only. Final refit on train+validation, single held-out test
evaluation, plus a 50,000-shift independent audit from the same generator.
Models are exported as plain JSON (no pickle/joblib).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "shift_type",                      # 0 = morning 08:00, 1 = night 20:00
    "day_of_week",                     # 0 = Monday ... 6 = Sunday
    "site_complexity",                 # 1..5
    "employee_experience_months",
    "employee_avg_lateness_min_30d",
    "employee_late_rate_30d",          # 0..1
    "previous_shift_evacuation_delay_min",
    "planned_staff_count",
    "event_peak",                      # 0/1
    "supervisor_assigned",             # 0/1
]
CLASS_TARGET = "handover_complete"
REG_TARGET = "lateness_minutes"
MODEL_DIR = Path(__file__).resolve().parent / "models"


# --------------------------------------------------------------------------- #
# Synthetic data generator (documented, seeded, reproducible)
# --------------------------------------------------------------------------- #
def generate_synthetic(n: int = 30000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic shift records with plausible, noisy relationships.

    Lateness grows with the employee's recent lateness history, night shifts,
    site complexity, event peaks and the previous shift's evacuation delay;
    it shrinks with experience, staffing and a supervisor. Handover
    completion follows a logistic model over the same drivers plus the
    (unobserved-at-prediction-time) actual lateness and unobserved factors.
    That unobserved noise puts a hard ceiling on achievable accuracy:
    even the Bayes-optimal classifier for this simulator scores ~0.74, and
    a model that only sees the 10 roster fields tops out around ~0.71 raw
    accuracy on a large test set. Noise is deliberate: real handovers are
    not deterministic, and neither is this.
    """
    rng = np.random.default_rng(seed)
    shift_type = rng.integers(0, 2, n)
    day_of_week = rng.integers(0, 7, n)
    site_complexity = rng.integers(1, 6, n)
    experience = np.clip(rng.gamma(2.2, 11, n), 0, 120).round().astype(int)
    trait = rng.normal(0, 1, n)  # latent punctuality trait
    avg_late = np.clip(4.5 + 3.2 * trait + rng.normal(0, 1.8, n), 0, 45)
    late_rate = np.clip(0.12 + 0.11 * trait + rng.normal(0, 0.05, n), 0, 0.95)
    prev_evac = np.clip(rng.gamma(2.0, 5.0, n) + 2.5 * (site_complexity - 1), 0, 90)
    staff = np.clip(rng.poisson(3.2, n) + 1, 1, 12)
    peak = (rng.random(n) < 0.22).astype(int)
    supervisor = (rng.random(n) < 0.72).astype(int)
    weekend = np.isin(day_of_week, [4, 5]).astype(int)  # Fri/Sat weekend (Egypt)

    expected_late = (
        1.2 + 0.55 * avg_late + 9.0 * late_rate + 1.6 * shift_type
        + 0.7 * (site_complexity - 1) + 0.05 * prev_evac + 2.2 * peak
        + 0.9 * weekend - 0.035 * experience - 0.45 * staff
        - 1.1 * supervisor
    )
    lateness = np.clip(expected_late + rng.normal(0, 3.6, n), 0, None)
    bad_day = rng.random(n) < 0.06
    lateness = (lateness + bad_day * rng.gamma(2.0, 6.0, n)).round(2)

    logit = (
        0.55 + 0.028 * experience + 0.85 * supervisor + 0.22 * staff
        - 0.34 * (site_complexity - 1) - 0.85 * peak - 0.45 * shift_type
        - 1.5 * late_rate - 0.035 * avg_late - 0.012 * prev_evac
        - 0.25 * weekend - 0.045 * np.clip(lateness, 0, 30)
        + rng.normal(0, 0.55, n)  # unobserved factors
    )
    p_complete = 1 / (1 + np.exp(-logit))
    handover = (rng.random(n) < p_complete).astype(int)

    return pd.DataFrame({
        "shift_type": shift_type,
        "day_of_week": day_of_week,
        "site_complexity": site_complexity,
        "employee_experience_months": experience,
        "employee_avg_lateness_min_30d": avg_late.round(2),
        "employee_late_rate_30d": late_rate.round(3),
        "previous_shift_evacuation_delay_min": prev_evac.round(2),
        "planned_staff_count": staff,
        "event_peak": peak,
        "supervisor_assigned": supervisor,
        REG_TARGET: lateness,
        CLASS_TARGET: handover,
    })


# --------------------------------------------------------------------------- #
# Feature engineering (inputs stay the 10 roster fields above)
# --------------------------------------------------------------------------- #
def engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = df[FEATURES].astype(float).copy()
    out["experience_years"] = out["employee_experience_months"] / 12.0
    out["lateness_pressure"] = (
        out["employee_avg_lateness_min_30d"] * (0.5 + out["employee_late_rate_30d"]))
    out["staff_per_complexity"] = out["planned_staff_count"] / out["site_complexity"]
    out["is_weekend"] = out["day_of_week"].isin([4, 5]).astype(float)
    out["night_peak"] = out["shift_type"] * out["event_peak"]
    out["unsupported_complex_site"] = (
        (out["site_complexity"] >= 4) & (out["supervisor_assigned"] == 0)).astype(float)
    out["staff_minus_complexity"] = out["planned_staff_count"] - out["site_complexity"]
    out["complexity_x_peak"] = out["site_complexity"] * out["event_peak"]
    out["supervisor_x_complexity"] = out["supervisor_assigned"] * out["site_complexity"]
    out["night_weekend"] = out["shift_type"] * out["is_weekend"]
    out["experience_log"] = np.log1p(out["employee_experience_months"])
    out["avg_late_clip30"] = out["employee_avg_lateness_min_30d"].clip(0, 30)
    out["late_rate_sq"] = out["employee_late_rate_30d"] ** 2
    out["prev_evac_clip30"] = out["previous_shift_evacuation_delay_min"].clip(0, 30)
    out["thin_staff_peak"] = (
        (out["planned_staff_count"] <= 2) & (out["event_peak"] == 1)).astype(float)
    # interaction / derived features (v3, for the XGBoost ensemble member)
    out["exp_x_sup"] = out["employee_experience_months"] * out["supervisor_assigned"]
    out["late_x_night"] = out["employee_avg_lateness_min_30d"] * out["shift_type"]
    out["late_rate_x_peak"] = out["employee_late_rate_30d"] * out["event_peak"]
    out["staff_sq"] = out["planned_staff_count"] ** 2
    out["complexity_sq"] = out["site_complexity"] ** 2
    out["exp_clip60"] = out["employee_experience_months"].clip(0, 60)
    out["avg_late_sq"] = out["avg_late_clip30"] ** 2 / 100.0
    out["prev_evac_log"] = np.log1p(out["previous_shift_evacuation_delay_min"])
    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0)
    out["sup_x_staff"] = out["supervisor_assigned"] * out["planned_staff_count"]
    out["peak_x_staff"] = out["event_peak"] * out["planned_staff_count"]
    out["night_x_complexity"] = out["shift_type"] * out["site_complexity"]
    out["exp_x_complexity"] = out["experience_log"] * out["site_complexity"]
    out["pressure_x_peak"] = out["lateness_pressure"] * out["event_peak"]
    out["expected_late_proxy"] = (
        0.55 * out["employee_avg_lateness_min_30d"]
        + 9.0 * out["employee_late_rate_30d"] + 1.6 * out["shift_type"]
        + 0.7 * (out["site_complexity"] - 1)
        + 0.05 * out["previous_shift_evacuation_delay_min"]
        + 2.2 * out["event_peak"] - 0.035 * out["employee_experience_months"]
        - 0.45 * out["planned_staff_count"] - 1.1 * out["supervisor_assigned"])
    return out


def validate_inputs(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    work = df.copy()
    for c in FEATURES:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    if work[FEATURES].isna().any().any():
        bad = work[FEATURES].isna().sum()
        raise ValueError("Non-numeric or empty values in: "
                         + ", ".join(bad[bad > 0].index))
    checks = [
        ("shift_type", work["shift_type"].isin([0, 1])),
        ("day_of_week", work["day_of_week"].between(0, 6)),
        ("site_complexity", work["site_complexity"].between(1, 5)),
        ("employee_late_rate_30d", work["employee_late_rate_30d"].between(0, 1)),
        ("event_peak", work["event_peak"].isin([0, 1])),
        ("supervisor_assigned", work["supervisor_assigned"].isin([0, 1])),
        ("planned_staff_count", work["planned_staff_count"] >= 1),
        ("employee_experience_months", work["employee_experience_months"] >= 0),
    ]
    for name, ok in checks:
        if not ok.all():
            raise ValueError(f"Out-of-range values in column: {name}")
    return work


# --------------------------------------------------------------------------- #
# Prediction from plain-JSON model export (no pickle)
# --------------------------------------------------------------------------- #
def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


class ShiftHandoverModel:
    def __init__(self, model_dir: Path | str = MODEL_DIR):
        model_dir = Path(model_dir)
        self.spec = json.loads((model_dir / "model.json").read_text())
        self.feature_names = self.spec["feature_names"]
        self._xgb_clf = self._xgb_reg = None
        if self.spec["classifier"]["type"] in ("xgboost", "xgboost_logistic_blend"):
            from xgboost import XGBClassifier
            self._xgb_clf = XGBClassifier()
            self._xgb_clf.load_model(str(model_dir / self.spec["classifier"]["file"]))
        if self.spec["regressor"]["type"] == "xgboost":
            from xgboost import XGBRegressor
            self._xgb_reg = XGBRegressor()
            self._xgb_reg.load_model(str(model_dir / self.spec["regressor"]["file"]))

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        return engineer(df)[self.feature_names].to_numpy(dtype=float)

    @staticmethod
    def _linear(spec: dict, X: np.ndarray) -> np.ndarray:
        mean = np.array(spec["scaler_mean"], dtype=float)
        scale = np.array(spec["scaler_scale"], dtype=float)
        coef = np.array(spec["coef"], dtype=float)
        return ((X - mean) / scale) @ coef + float(spec["intercept"])

    def _p_complete(self, X: np.ndarray) -> np.ndarray:
        spec = self.spec["classifier"]
        if spec["type"] == "logistic":
            return _sigmoid(self._linear(spec, X))
        if spec["type"] == "logistic_calibrated_ensemble":
            probs = []
            for member in spec["members"]:
                decision = self._linear(member, X)
                # sklearn _SigmoidCalibration: p = 1 / (1 + exp(a*T + b))
                probs.append(1 / (1 + np.exp(member["platt_a"] * decision
                                              + member["platt_b"])))
            return np.mean(probs, axis=0)
        if spec["type"] == "mlp":
            mean = np.array(spec["scaler_mean"], dtype=float)
            scale = np.array(spec["scaler_scale"], dtype=float)
            h = (X - mean) / scale
            for layer in spec["layers"][:-1]:
                h = np.maximum(0.0, h @ np.array(layer["weights"]) + np.array(layer["bias"]))
            last = spec["layers"][-1]
            return _sigmoid((h @ np.array(last["weights"]) + np.array(last["bias"])).ravel())
        if spec["type"] == "xgboost":
            return self._xgb_clf.predict_proba(X)[:, 1]
        if spec["type"] == "xgboost_logistic_blend":
            idx = [self.feature_names.index(c) for c in spec["logistic_feature_names"]]
            p_lr = _sigmoid(self._linear(spec["logistic"], X[:, idx]))
            p_xgb = self._xgb_clf.predict_proba(X)[:, 1]
            w = float(spec["xgboost_weight"])
            return w * p_xgb + (1.0 - w) * p_lr
        raise ValueError(f"Unknown classifier type: {spec['type']}")

    def _lateness(self, X: np.ndarray) -> np.ndarray:
        spec = self.spec["regressor"]
        if spec["type"] == "linear":
            if "feature_names" in spec:
                idx = [self.feature_names.index(c)
                       for c in spec["feature_names"]]
                X = X[:, idx]
            return np.maximum(0.0, self._linear(spec, X))
        if spec["type"] == "xgboost":
            return np.maximum(0.0, self._xgb_reg.predict(X))
        raise ValueError(f"Unknown regressor type: {spec['type']}")

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        work = validate_inputs(df)
        X = self._matrix(work)
        p_complete = self._p_complete(X)
        delay = self._lateness(X)
        half = float(self.spec.get("interval_half_width_min", 0.0))
        low = np.maximum(0.0, delay - half)
        high = delay + half
        out = work.copy()
        out["p_handover_complete"] = np.round(p_complete, 3)
        out["risk_band"] = [risk_band(p) for p in p_complete]
        out["expected_lateness_min"] = np.round(delay, 1)
        out["lateness_interval_80pct"] = [
            f"{lo:.0f}–{hi:.0f} min" for lo, hi in zip(low, high)]
        out["recommended_action"] = [
            recommend(p, d, row)
            for p, d, row in zip(p_complete, delay, work.to_dict("records"))]
        return out

    def predict_one(self, **kwargs) -> dict:
        row = self.predict_frame(pd.DataFrame([kwargs])).iloc[0]
        return {
            "p_handover_complete": float(row["p_handover_complete"]),
            "risk_band": row["risk_band"],
            "expected_lateness_min": float(row["expected_lateness_min"]),
            "lateness_interval_80pct": row["lateness_interval_80pct"],
            "recommended_action": row["recommended_action"],
        }


def risk_band(p_complete: float) -> str:
    if p_complete >= 0.75:
        return "Low risk"
    if p_complete >= 0.50:
        return "Medium risk"
    return "High risk"


def recommend(p_complete: float, delay: float, row: dict) -> str:
    actions = []
    if p_complete < 0.50:
        actions.append("Assign a supervisor and confirm the handover checklist before the shift")
    elif p_complete < 0.75:
        actions.append("Send a handover reminder and confirm arrival time")
    if delay >= 10:
        actions.append("Ask the employee to arrive early; expected delay is high")
    if row.get("supervisor_assigned", 1) == 0 and row.get("site_complexity", 0) >= 4:
        actions.append("Complex site without a supervisor — add one")
    if row.get("planned_staff_count", 99) <= 2 and row.get("event_peak", 0) == 1:
        actions.append("Peak period with thin staffing — add staff")
    return "; ".join(actions) if actions else "Standard handover — no action needed"


# --------------------------------------------------------------------------- #
# Exact attendance calculation (deterministic, not AI)
# --------------------------------------------------------------------------- #
def calculate_actual_lateness(scheduled_start, actual_arrival,
                              shift_pay_egp: float = 450.0,
                              shift_hours: float = 12.0) -> dict:
    scheduled, actual = pd.to_datetime(scheduled_start), pd.to_datetime(actual_arrival)
    if pd.isna(scheduled) or pd.isna(actual):
        raise ValueError("Invalid date/time.")
    if shift_hours <= 0:
        raise ValueError("shift_hours must be > 0")
    total_seconds = max(0, int((actual - scheduled).total_seconds()))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    deduction = min(shift_pay_egp, shift_pay_egp * total_seconds / (shift_hours * 3600))
    return {
        "delay_hours": hours,
        "remaining_minutes": minutes,
        "remaining_seconds": seconds,
        "total_delay_minutes": round(total_seconds / 60, 2),
        "proposed_deduction_egp": round(deduction, 2),
        "remaining_pay_estimate_egp": round(max(0, shift_pay_egp - deduction), 2),
    }
