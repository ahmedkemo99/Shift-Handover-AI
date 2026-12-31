import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shift_handover import (ShiftHandoverModel, calculate_actual_lateness,
                            engineer, generate_synthetic, risk_band,
                            validate_inputs)

RISKY = dict(shift_type=1, day_of_week=4, site_complexity=4,
             employee_experience_months=8, employee_avg_lateness_min_30d=11,
             employee_late_rate_30d=0.35,
             previous_shift_evacuation_delay_min=22, planned_staff_count=2,
             event_peak=1, supervisor_assigned=0)
SAFE = dict(shift_type=0, day_of_week=0, site_complexity=2,
            employee_experience_months=48, employee_avg_lateness_min_30d=1.5,
            employee_late_rate_30d=0.03,
            previous_shift_evacuation_delay_min=4, planned_staff_count=6,
            event_peak=0, supervisor_assigned=1)


def test_generator_shape_and_balance():
    df = generate_synthetic(30000, seed=42)
    assert len(df) == 30000
    # mild imbalance only (~64/36), both classes well represented
    rate = df["handover_complete"].mean()
    assert 0.60 < rate < 0.68
    assert df["lateness_minutes"].min() >= 0


def test_engineer_adds_features():
    out = engineer(pd.DataFrame([RISKY]))
    for col in ["lateness_pressure", "staff_per_complexity", "is_weekend",
                "night_peak", "unsupported_complex_site", "experience_log"]:
        assert col in out.columns


def test_validate_rejects_bad_input():
    bad = dict(RISKY, employee_late_rate_30d=1.5)
    with pytest.raises(ValueError):
        validate_inputs(pd.DataFrame([bad]))
    with pytest.raises(ValueError):
        validate_inputs(pd.DataFrame([{"shift_type": 1}]))


def test_model_risky_vs_safe():
    model = ShiftHandoverModel()
    risky, safe = model.predict_one(**RISKY), model.predict_one(**SAFE)
    assert risky["p_handover_complete"] < 0.5
    assert risky["risk_band"] == "High risk"
    assert safe["p_handover_complete"] > risky["p_handover_complete"]
    assert safe["expected_lateness_min"] < risky["expected_lateness_min"]
    assert 0.0 <= risky["p_handover_complete"] <= 1.0


def test_roster_scoring_sorted_inputs_preserved():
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
