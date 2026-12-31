# Shift Handover AI

**Will this shift hand over cleanly — and how late might it start?**

Shift Handover AI scores an upcoming shift (or a whole roster CSV) before it
starts and returns:

- the **probability of a complete handover** with a Low / Medium / High risk band,
- the **expected lateness in minutes**, with a calibrated 80% prediction interval,
- a concrete **recommended action** (assign a supervisor, add staff, send a
  reminder, ask for early arrival) instead of just a number.

![Score one shift](assets/shift_gui_text_v2.png)
![Score a roster CSV](assets/shift_gui_file_v2.png)

## Honest scope — read this first

The training data in `data/shift_handover_synthetic.csv` is **synthetic**
(30,000 generated shifts, 64.2% complete handovers, mean lateness 6.3 min).
The original Colab notebook trained on a synthetic CSV uploaded from a project
ZIP; that CSV was not stored in Drive, so the dataset here is regenerated
with the documented, seeded generator in `shift_handover.py`
(`generate_synthetic`), keeping the original 10-feature schema.

So every metric below measures **how well the models learn the simulation**,
not real company performance. The value of the project is the end-to-end
system — imbalance handling, validation protocol, calibration, intervals,
batch scoring, actions — which is ready to retrain on real roster/attendance
records. Never use these scores to judge a real employee.

## Inputs (10 roster fields)

`shift_type` (0 morning 08:00 / 1 night 20:00), `day_of_week` (0 Mon – 6 Sun),
`site_complexity` (1–5), `employee_experience_months`,
`employee_avg_lateness_min_30d`, `employee_late_rate_30d`,
`previous_shift_evacuation_delay_min`, `planned_staff_count`, `event_peak`,
`supervisor_assigned`. Engineered features add lateness pressure,
staff-per-complexity, weekend (Fri/Sat), night×peak, complexity interactions
and unsupported-complex-site flags.

## Method — imbalance and overfitting handled explicitly

- Stratified **70/15/15 train/validation/test** split (seed 42) on 30,000
  shifts. Candidates are compared on validation only; the winner is refit on
  train+validation and the test split (4,500 shifts) is used **once**.
- **Class imbalance (~64/36)** is handled with balanced / sqrt-balanced /
  power-0.75 sample weights. The test set is never resampled — it keeps the
  natural prevalence, so raw accuracy stays honest.
- Selection rule, fixed in advance: highest validation **macro-F1** among
  candidates keeping validation **accuracy ≥ 0.69**. Raw accuracy alone
  rewards ignoring the minority "incomplete handover" class; macro-F1 and
  balanced accuracy do not.
- Only **regularized** models compete (logistic regression, shallow XGBoost,
  an MLP with weight decay + early stopping). Winner probabilities are
  **Platt-calibrated** with 5-fold CV.
- **Overfitting check:** train+validation accuracy 0.694 vs test 0.692, and
  5-fold CV balanced accuracy 0.678 ± 0.005 — no meaningful gap.
- Lateness interval: **conformal half-width** from validation residuals, so
  the nominal 80% interval actually covers ~80% on test.
- Models export as **plain JSON** (coefficients + calibration), no pickle.

## Results (held-out test, 4,500 synthetic shifts)

| Task | Selected model | Test result | Baseline |
|---|---|---|---|
| Handover complete? | Logistic Regression, power-0.75 balanced weights, Platt-calibrated | Accuracy **0.692**, Balanced Accuracy **0.682**, Macro-F1 **0.675**, ROC-AUC **0.749** | Majority class 0.642 |
| Lateness minutes | Huber regression | MAE **3.07 min**, RMSE 4.65, R² 0.29 | Median MAE 4.06 min (−24%) |
| 80% lateness interval | Conformal ±4.5 min | Coverage **80.2%** | — |

Confusion matrix (rows = actual incomplete/complete):
`[[1044, 569], [816, 2071]]` — incomplete-handover recall **0.647**,
complete recall 0.717. The two classes are now caught at comparable rates;
that is what "no imbalance" costs and buys.

### Why not higher raw accuracy? The ceiling is real.

An earlier version of this package reported Accuracy 0.724 — on a
1,000-shift test split. Replicated on a large independent test set, that
recipe scores ~0.712, and it only catches ~44% of incomplete handovers
(balanced accuracy ~0.65). The simulator contains unobserved noise, so even
the Bayes-optimal classifier caps out around 0.74, and a model seeing only
the 10 roster fields tops out around ~0.71 raw accuracy. Chasing a higher
headline number would mean either ignoring the minority class or making the
simulation easier — both dishonest. This version trades a few points of
majority-inflated accuracy for balanced accuracy 0.682, macro-F1 0.675 and
minority recall 0.647, measured on 4,500 held-out shifts instead of 1,000.

## Run it

```bash
pip install -r requirements.txt
python train.py        # retrains, rewrites models/model.json and results/metrics.json
python app.py          # Gradio demo: one shift by form, or a roster CSV
python -m pytest tests/ -q
```

Try `data/sample_upcoming_shifts.csv` (12 shifts) in the roster tab: 5 come
back high risk, 2 medium, average completion probability 50%, average
expected lateness 8.1 min — sorted riskiest-first so a supervisor can fix
staffing before the shift, not after a failed handover. The risky night
shift in the screenshot scores 3% completion chance and 16.9 min expected
lateness (80% interval 12–21 min).

## Layout

- `Shift_Handover_AI.ipynb` — cleaned notebook (reads `data/…csv`, no Colab upload)
- `shift_handover.py` — generator, validation, feature engineering, JSON-model prediction, exact lateness/pay calculator
- `train.py` — imbalance-aware model comparison, calibration, conformal interval, metrics
- `app.py` — Gradio demo (manual form + roster CSV tabs)
- `models/model.json`, `results/metrics.json`, `tests/`, `assets/`
