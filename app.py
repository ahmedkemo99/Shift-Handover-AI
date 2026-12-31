"""Gradio demo: score one shift from a form, or a whole roster CSV."""
import gradio as gr
import pandas as pd

from shift_handover import FEATURES, ShiftHandoverModel

MODEL = ShiftHandoverModel()
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def score_one(shift, day, complexity, experience, avg_late, late_rate_pct,
              prev_evac, staff, peak, supervisor):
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
                "Demo trained on synthetic data; retrain on real records before use.")
    with gr.Tab("Score one shift"):
        with gr.Row():
            shift = gr.Radio(["Morning 08:00", "Night 20:00"], value="Night 20:00", label="Shift")
            day = gr.Dropdown(DAYS, value="Friday", label="Day of week")
            complexity = gr.Slider(1, 5, value=4, step=1, label="Site complexity (1–5)")
            experience = gr.Number(value=8, label="Experience (months)")
        with gr.Row():
            avg_late = gr.Number(value=11, label="Avg lateness, last 30 days (min)")
            late_rate = gr.Number(value=35, label="Late-shift rate (%)")
            prev_evac = gr.Number(value=22, label="Previous evacuation delay (min)")
            staff = gr.Slider(1, 12, value=2, step=1, label="Planned staff")
        with gr.Row():
            peak = gr.Radio(["Yes", "No"], value="Yes", label="Event peak period")
            supervisor = gr.Radio(["Yes", "No"], value="No", label="Supervisor assigned")
        out_one = gr.Textbox(label="Handover forecast", lines=4)
        gr.Button("Score shift").click(
            score_one,
            [shift, day, complexity, experience, avg_late, late_rate,
             prev_evac, staff, peak, supervisor], out_one)
    with gr.Tab("Score a roster CSV"):
        gr.Markdown("CSV with the 10 roster fields: " + ", ".join(f"`{c}`" for c in FEATURES)
                    + ". Try `data/sample_upcoming_shifts.csv`.")
        roster = gr.File(label="Upcoming roster CSV", file_types=[".csv"])
        out_roster = gr.Textbox(label="Roster result", lines=16)
        gr.Button("Score roster").click(score_roster, roster, out_roster)

if __name__ == "__main__":
    demo.launch()
