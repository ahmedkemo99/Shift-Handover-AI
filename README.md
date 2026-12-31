# Shift Handover AI

**Will this shift hand over cleanly — and how late might it start?**

Shift Handover AI scores an upcoming shift (or a whole roster CSV) before it
starts and returns:

- the **probability of a complete handover** with a Low / Medium / High risk band,
- the **expected lateness in minutes**, with a calibrated 80% prediction interval,
- a concrete **recommended action** (assign a supervisor, add staff, send a
  reminder, ask for early arrival) instead of just a number.

![Score one shift](assets/shift_gui_text_v3.png)
![Score a roster CSV](assets/shift_gui_file_v3.png)

## Honest scope — read this first

The training data in `data/shift_handover_synthetic.csv` is **synthetic**
(30,000 generated shifts, 64.2% complete handovers, mean lateness 6.3 min).
The original Colab notebook trained on a synthetic CSV uploaded from a project
ZIP; that CSV was not stored in Drive, so the dataset here is regenerated
with the documented, seeded generator in `shift_handover.py`
(`generate_synthetic`), keeping the original 10-feature schema and the same
noise level — the simulation was not made easier to inflate accuracy.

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
staff-per-complexity, weekend (Fri/Sat), night×peak, complexity interactions,
unsupported-complex-site flags, plus interaction/derived features for the
XGBoost ensemble member (experience×supervisor, lateness×night, cyclical
day-of-week, an expected-lateness proxy, …).

## Method — advanced models, imbalance and overfitting handled explicitly

- Stratified **70/15/15 train/validation/test** split (seed 42) on 30,000
  shifts. The winner is refit on train+validation and the test split
  (4,500 shifts) is used **once**. A separate **50,000-shift audit**
  (seed 777, same generator) was never used for selection.
- **Candidates tuned by 5-fold CV AUC on the train split only**
  (regularized/shallow configs, class-weight powers 0 and 0.75):
  XGBoost, LightGBM, CatBoost, HistGradientBoosting, an MLP with weight
  decay + early stopping, ExtraTrees, logistic regression — plus stacking
  and soft-voting ensembles of them, compared on validation.
- **Class imbalance (~64/36)** is handled with balanced sample weights where
  they help, and — for the shipped ensemble — a **decision threshold chosen
  on validation only** (0.595): maximize raw accuracy subject to balance
  floors (balanced accuracy ≥ 0.675, incomplete-handover recall ≥ 0.60,
  macro-F1 ≥ 0.67), so accuracy cannot be bought by ignoring the minority
  class. The test set is never resampled; it keeps the natural prevalence.
- **Winner: soft-voting ensemble** — 0.5 × tuned XGBoost (depth 2, 600
  trees, lr 0.03, interaction features) + 0.5 × regularized logistic
  regression. On validation, XGBoost alone reached accuracy 0.703,
  LightGBM 0.699, CatBoost 0.700, stacking 0.698; the ensemble was the
  most stable across validation, CV and the independent audit.
- **Overfitting check (all numbers in `results/metrics.json`):**
  train+validation fit accuracy 0.702 vs test 0.695 (gap 0.006);
  5-fold OOF CV accuracy **0.698 ± 0.005**, balanced accuracy
  0.678 ± 0.007, ROC-AUC 0.748 ± 0.007 — no meaningful gap, stable folds.
- Lateness: Huber regression beat MAE-loss XGBoost/LightGBM/CatBoost on
  validation, so Huber stayed. Interval: **conformal half-width** from
  validation residuals, so the nominal 80% interval covers ~80% on test.
- Models export as **plain JSON** (XGBoost JSON + logistic coefficients),
  no pickle.

## Results (held-out test, 4,500 synthetic shifts; threshold 0.595 from validation)

| Task | Selected model | Test result | Baseline / previous |
|---|---|---|---|
| Handover complete? | XGBoost + Logistic Regression soft-voting ensemble | Accuracy **0.695**, Balanced Accuracy **0.681**, Macro-F1 **0.676**, ROC-AUC **0.748** | Majority 0.642; previous logistic-only Accuracy 0.692, Balanced 0.682, Macro-F1 0.675 |
| Independent audit (50,000 shifts, seed 777) | same ensemble | Accuracy **0.699**, Balanced Accuracy **0.678**, Macro-F1 **0.675** | previous model on same audit: Accuracy 0.696, Balanced 0.680, Macro-F1 0.674 |
| Lateness minutes | Huber regression | MAE **3.07 min**, RMSE 4.65, R² 0.29 | Median MAE 4.06 min (−24%) |
| 80% lateness interval | Conformal ±4.5 min | Coverage **80.2%** | — |

Confusion matrix (rows = actual incomplete/complete):
`[[1016, 597], [774, 2113]]` — incomplete-handover recall **0.630**,
complete recall 0.732. Honest trade-off vs the previous logistic-only model:
raw accuracy and macro-F1 went up, balanced accuracy is essentially
unchanged (−0.001), and minority recall traded ~2 points (0.647 → 0.630) —
still far above the ~0.44 of a majority-leaning recipe.

### Why not 0.724+ raw accuracy? The ceiling is real.

An earlier version reported Accuracy 0.724 — on a 1,000-shift test split.
On large independent test sets that recipe scores ~0.71 and catches only
~44% of incomplete handovers (balanced accuracy ~0.65). The simulator
contains unobserved noise, so even the Bayes-optimal classifier caps out
around 0.74, and a model seeing only the 10 roster fields tops out around
~0.71 raw accuracy — and only by sacrificing the minority class. Every
advanced model tried here (XGBoost, LightGBM, CatBoost, MLP, stacking)
landed at the same ROC-AUC ceiling (~0.748); the ensemble squeezes the
best honest accuracy out of that ceiling without collapsing balance or
overfitting. Chasing a higher headline number would mean either ignoring
the minority class or making the simulation easier — both dishonest.

## Run it

```bash
pip install -r requirements.txt
python train.py        # retrains, rewrites models/ and results/metrics.json
python app.py          # Gradio demo: one shift by form, or a roster CSV
python -m pytest tests/ -q
```

Try `data/sample_upcoming_shifts.csv` (12 shifts) in the roster tab: 5 come
back high risk, 1 medium, average completion probability 54%, average
expected lateness 8.1 min — sorted riskiest-first so a supervisor can fix
staffing before the shift, not after a failed handover. The risky night
shift in the screenshot scores 5% completion chance and 16.9 min expected
lateness (80% interval 12–21 min).

## Layout

- `Shift_Handover_AI.ipynb` — cleaned notebook (reads `data/…csv`, no Colab upload)
- `shift_handover.py` — generator, validation, feature engineering, JSON-model prediction, exact lateness/pay calculator
- `train.py` — candidate comparison, ensemble, threshold selection, conformal interval, metrics
- `app.py` — Gradio demo (manual form + roster CSV tabs)
- `models/model.json` + `models/classifier_xgboost.json`, `results/metrics.json`, `tests/`, `assets/`
