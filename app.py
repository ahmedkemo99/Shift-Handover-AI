"""Gradio demo v4: score one shift from a form, or a whole roster CSV."""
import gradio as gr
import pandas as pd

from shift_handover import FEATURES, NOTES_FIELD, ShiftHandoverModel

MODEL = ShiftHandoverModel()
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
RISKY_NOTES = ("One equipment fault open, technician informed. "
               "Some pending tasks for the next shift. "
               "Checklist ready and prepared.")


def score_one(shift, day, complexity, experience, avg_late, late_rate_pct,
              prev_evac, staff, peak, supervisor, team_exp, team_late_pct,
              team_complete_pct, required, overtime, consecutive, faults,
              pending, overlap, checklist, certified, commute, traffic,
              weather, notes):
    result = MODEL.predict_one(
        shift_type=1 if shift.startswith("Night") else 0,
        day_of_week=DAYS.index(day),
        site_complexity=int(complexity),
        employee_experience_months=float(experience),
        employee_avg_lateness_min_30d=float(avg_late),
        employee_late_rate_30d=float(late_rate_pct) / 100.0,
        previous_shift_evacuation_delay_min=float(prev_evac),
        planned_staff_count=int(staff),
        event_peak=1 if peak == "Yes" else 0,
        supervisor_assigned=1 if supervisor == "Yes" else 0,
        team_avg_experience_months=float(team_exp),
        team_late_rate_30d=float(team_late_pct) / 100.0,
        team_handover_complete_rate_30d=float(team_complete_pct) / 100.0,
        required_staff_count=int(required),
        overtime_hours_7d=float(overtime),
        consecutive_shifts_worked=int(consecutive),
        open_equipment_faults=int(faults),
        pending_tasks_count=int(pending),
        handover_overlap_minutes=float(overlap),
        checklist_prepared=1 if checklist == "Yes" else 0,
        employee_certified=1 if certified == "Yes" else 0,
        commute_distance_km=float(commute),
        expected_traffic_delay_min=float(traffic),
        weather_severity=int(weather),
        handover_notes=notes or "",
    )
    return (
        f"{result['risk_band']} — chance of a complete handover: "
        f"{result['p_handover_complete']:.0%}\n"
        f"Expected lateness: {result['expected_lateness_min']:.1f} min "
        f"(80% interval {result['lateness_interval_80pct']})\n"
        f"Recommended action: {result['recommended_action']}"
    )


def score_roster(file):
    if file is None:
        return "Upload a roster CSV first."
    df = pd.read_csv(file.name)
    scored = MODEL.predict_frame(df)
    cols = [c for c in ["shift_id", "site"] if c in scored.columns]
    scored = scored.sort_values("p_handover_complete")
    lines = [f"{len(scored)} shifts scored, riskiest first. "
             f"High risk: {(scored['risk_band'] == 'High risk').sum()}, "
             f"medium: {(scored['risk_band'] == 'Medium risk').sum()}, "
             f"average completion chance {scored['p_handover_complete'].mean():.0%}, "
             f"average expected lateness {scored['expected_lateness_min'].mean():.1f} min."]
    for _, row in scored.iterrows():
        label = " · ".join(str(row[c]) for c in cols) or "shift"
        lines.append(
            f"{label}: {row['p_handover_complete']:.0%} complete, "
            f"{row['expected_lateness_min']:.1f} min late, {row['risk_band']} — "
            f"{row['recommended_action']}")
    return "\n".join(lines)


with gr.Blocks(title="Shift Handover AI") as demo:
    gr.Markdown("# Shift Handover AI\n"
                "Will this shift hand over cleanly — and how late might it start? "
                "Uses team history, staffing vs required, fatigue, open faults, "
                "pending tasks, overlap, checklist, traffic/weather and the "
                "outgoing team's notes. Demo trained on synthetic data; "
                "retrain on real records before use.")
    with gr.Tab("Score one shift"):
        with gr.Row():
            shift = gr.Radio(["Morning 08:00", "Night 20:00"], value="Night 20:00", label="Shift")
            day = gr.Dropdown(DAYS, value="Friday", label="Day of week")
            complexity = gr.Slider(1, 5, value=3, step=1, label="Site complexity (1–5)")
            experience = gr.Number(value=16, label="Experience (months)")
        with gr.Row():
            avg_late = gr.Number(value=5, label="Avg lateness, last 30 days (min)")
            late_rate = gr.Number(value=18, label="Late-shift rate (%)")
            prev_evac = gr.Number(value=12, label="Previous evacuation delay (min)")
            staff = gr.Slider(1, 14, value=4, step=1, label="Planned staff")
        with gr.Row():
            required = gr.Slider(1, 12, value=5, step=1, label="Required staff")
            peak = gr.Radio(["Yes", "No"], value="Yes", label="Event peak period")
            supervisor = gr.Radio(["Yes", "No"], value="Yes", label="Supervisor assigned")
            checklist = gr.Radio(["Yes", "No"], value="Yes", label="Checklist prepared")
        with gr.Row():
            team_exp = gr.Number(value=28, label="Team avg experience (months)")
            team_late = gr.Number(value=16, label="Team late rate (%)")
            team_complete = gr.Number(value=70, label="Team handover complete rate (%)")
            certified = gr.Radio(["Yes", "No"], value="No", label="Employee certified")
        with gr.Row():
            overtime = gr.Number(value=8, label="Overtime last 7 days (hours)")
            consecutive = gr.Slider(0, 10, value=2, step=1, label="Consecutive shifts")
            faults = gr.Slider(0, 10, value=1, step=1, label="Open equipment faults")
            pending = gr.Slider(0, 20, value=3, step=1, label="Pending tasks")
        with gr.Row():
            overlap = gr.Number(value=20, label="Handover overlap (minutes)")
            commute = gr.Number(value=16, label="Commute distance (km)")
            traffic = gr.Number(value=7, label="Expected traffic delay (min)")
            weather = gr.Slider(0, 3, value=1, step=1, label="Weather severity (0–3)")
        notes = gr.Textbox(value=RISKY_NOTES, lines=3,
                           label="Outgoing team's handover notes")
        out_one = gr.Textbox(label="Handover forecast", lines=4)
        gr.Button("Score shift").click(
            score_one,
            [shift, day, complexity, experience, avg_late, late_rate,
             prev_evac, staff, peak, supervisor, team_exp, team_late,
             team_complete, required, overtime, consecutive, faults,
             pending, overlap, checklist, certified, commute, traffic,
             weather, notes], out_one)
    with gr.Tab("Score a roster CSV"):
        gr.Markdown("CSV with the roster fields: "
                    + ", ".join(f"`{c}`" for c in FEATURES)
                    + f", plus `{NOTES_FIELD}` text. "
                    "Try `data/sample_upcoming_shifts.csv`.")
        roster = gr.File(label="Upcoming roster CSV", file_types=[".csv"])
        out_roster = gr.Textbox(label="Roster result", lines=16)
        gr.Button("Score roster").click(score_roster, roster, out_roster)

if __name__ == "__main__":
    demo.launch()
