import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shift_handover import (ShiftHandoverModel, calculate_actual_lateness,
                            engineer, generate_synthetic, notes_features,
                            risk_band, validate_inputs)

RISKY = dict(
    shift_type=1, day_of_week=4, site_complexity=4,
    employee_experience_months=8, employee_avg_lateness_min_30d=11,
    employee_late_rate_30d=0.35, previous_shift_evacuation_delay_min=22,
    planned_staff_count=2, event_peak=1, supervisor_assigned=0,
    team_avg_experience_months=14, team_late_rate_30d=0.28,
    team_handover_complete_rate_30d=0.55, required_staff_count=5,
    overtime_hours_7d=26, consecutive_shifts_worked=6,
    open_equipment_faults=4, pending_tasks_count=9,
    handover_overlap_minutes=5, checklist_prepared=0, employee_certified=0,
    commute_distance_km=28, expected_traffic_delay_min=18, weather_severity=2,
    handover_notes=("Several equipment faults still open, generator alarm "
                    "unresolved. Many pending tasks carried over, urgent "
                    "follow-up needed. Short staffed tonight, cover "
                    "unconfirmed. Handover checklist not prepared yet. "
                    "Heavy rain expected, roads congested."))
SAFE = dict(
    shift_type=0, day_of_week=0, site_complexity=2,
    employee_experience_months=48, employee_avg_lateness_min_30d=1.5,
    employee_late_rate_30d=0.03, previous_shift_evacuation_delay_min=4,
    planned_staff_count=6, event_peak=0, supervisor_assigned=1,
    team_avg_experience_months=60, team_late_rate_30d=0.05,
    team_handover_complete_rate_30d=0.92, required_staff_count=5,
    overtime_hours_7d=2, consecutive_shifts_worked=1,
    open_equipment_faults=0, pending_tasks_count=1,
    handover_overlap_minutes=35, checklist_prepared=1, employee_certified=1,
    commute_distance_km=6, expected_traffic_delay_min=3, weather_severity=0,
    handover_notes=("All systems normal and stable. Task list complete and "
                    "briefed. Checklist ready and prepared."))


def test_generator_shape_and_balance():
    df = generate_synthetic(40000, seed=42)
    assert len(df) == 40000
    rate = df["handover_complete"].mean()  # mild imbalance only
    assert 0.55 < rate < 0.65
    assert df["lateness_minutes"].min() >= 0
    assert df["handover_notes"].str.len().min() > 20


def test_notes_nlp_direction():
    risky = notes_features(RISKY["handover_notes"])
    safe = notes_features(SAFE["handover_notes"])
    assert risky["notes_risk_score"] > safe["notes_risk_score"]
    assert risky["notes_urgent_count"] >= 1
    assert safe["notes_positive_count"] >= 3


def test_engineer_adds_features():
    out = engineer(pd.DataFrame([RISKY]))
    for col in ["staffing_ratio", "fatigue_score", "site_load", "readiness",
                "notes_risk_score", "team_reliability"]:
        assert col in out.columns
    assert out.iloc[0]["staffing_ratio"] == pytest.approx(0.4)


def test_validate_rejects_bad_input():
    with pytest.raises(ValueError):
        validate_inputs(pd.DataFrame([dict(RISKY, employee_late_rate_30d=1.5)]))
    with pytest.raises(ValueError):
        validate_inputs(pd.DataFrame([{"shift_type": 1}]))
    with pytest.raises(ValueError):
        validate_inputs(pd.DataFrame([dict(RISKY, weather_severity=9)]))


def test_model_risky_vs_safe():
    model = ShiftHandoverModel()
    risky, safe = model.predict_one(**RISKY), model.predict_one(**SAFE)
    assert risky["p_handover_complete"] < 0.5
    assert risky["risk_band"] == "High risk"
    assert safe["p_handover_complete"] > 0.75
    assert safe["expected_lateness_min"] < risky["expected_lateness_min"]


def test_roster_scoring():
    model = ShiftHandoverModel()
    roster = pd.read_csv(Path(__file__).parent.parent
                         / "data" / "sample_upcoming_shifts.csv")
    scored = model.predict_frame(roster)
    assert len(scored) == 12
    assert scored["p_handover_complete"].between(0, 1).all()
    assert (scored["risk_band"] == "High risk").sum() >= 3


def test_risk_band_thresholds():
    assert risk_band(0.9) == "Low risk"
    assert risk_band(0.6) == "Medium risk"
    assert risk_band(0.2) == "High risk"


def test_actual_lateness_calculator():
    out = calculate_actual_lateness("2026-12-31 20:00", "2026-12-31 20:30")
    assert out["total_delay_minutes"] == 30.0
    assert out["proposed_deduction_egp"] == pytest.approx(450 * 0.5 / 12)
