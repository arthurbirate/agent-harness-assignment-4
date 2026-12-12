# Assignment 4 workspace

Start with [setup and verification](../README.md#setup). See the [A4 route](../docs/assignments/A4.md) and [A4.md](../A4.md) for the specification and results.

## Eligibility, PLUTO join, and labels

- Rebuild from the repository root with `uv run --locked python -m assignment_4.build_dataset`. It reports the counts and writes `data/processed/development.csv`.
- Run `uv run --locked python -m unittest -v assignment_4.test_pipeline` for eligibility, join, label, feature, and export checks.
- The join uses PLUTO ZIP and checks that one lot key cannot multiply sales. Exact repeat rows are flagged for review. Keep ambiguous transactions until reviewed.
- Reserve the full-year build and its counts for the approved final evaluation after the model is frozen.

## Reusable features

- Import `extract_features` from `assignment_4.features`. Pass a PLUTO record and a valid sale date. The output follows `FEATURE_NAMES` and uses `None` for missing values.
- Use the same function in A5 after resolving the address to a PLUTO lot. Model preprocessing stays outside this module.

## Development CSV

- The columns are `sale_date`, the six `FEATURE_NAMES` in order, and `target`. Use the date for splits and the target as the label. The six features are the model inputs.
- Read `sale_date` as an ISO date. Read `building_age` and `residential_unit_count` as nullable integers, `building_type` and `zip_code` as text, both areas as nullable floats, and `target` as a binary integer. Blank cells represent missing features.
- The file and its output directory are ignored by Git. Sale price, address, lot IDs, comparison counts, and comparison medians stay out of the CSV.

## Development verification

- Two rebuilds produced the same SHA-256 hash. All 12 pipeline tests passed.
- The export has 3,750 labeled sales from January 2 through June 30, 2025. Class 1 has 2,030 rows (54.13%), which matches the course reference of 54.1% at its stated precision.
- The development join and label counts match A3. The export has 18 building types, 59 valid ZIPs, and 27 A8 sales with shared measurements masked.
- The [final checks](../A4.md#final-holdout-evaluation) matched the full-year and July–December reference counts.

## Experiment preparation

- Use January–June only. Validate March through June one month at a time using all earlier development months. Each train and validation fold must contain both classes.
- Fill missing numbers with training-fold medians. In Run 03, impute areas on the original scale, apply `log1p`, then scale. Scale logistic numeric inputs and keep forest numeric inputs on their original scale. Leave one-hot columns as 0 or 1.
- Run `uv run --locked python -m unittest -v assignment_4.test_experiment` for fold, preprocessing, and prior checks on synthetic data.

## Baseline benchmark

- From the repository root, run `uv run --locked python -m assignment_4.run_experiment --config "assignment_4/experiments/00_prior.json"`.
- Run 00 fits one training-prior classifier per month. The result beside the config reports each fold’s probability and Brier loss, the equally weighted mean, elapsed time, and rerun command.

## Run 01 — Logistic regression

- Run `uv run --locked python -m assignment_4.run_experiment --config "assignment_4/experiments/01_logistic.json"` after Run 00.
- The search fits preprocessing inside each training fold. The result records all eight sampled `C` values so the approved logistic comparisons can reuse them.

Run 01 emitted this warning in the locked environment:

```text
FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
```

The locked version still supports `C`, so Run 01 completed with the approved settings. A future upgrade to 1.14 would require mapping the same sampled values to `alpha = 1/C` and checking that scores still match.

## Run 02 — Random forest

- Run `uv run --locked python -m assignment_4.run_experiment --config "assignment_4/experiments/02_random_forest.json"` after Runs 00 and 01.
- Run 02 uses the same six features and folds, with median imputation and unscaled numeric inputs. The result records the 16 candidates and compares the winning score with both earlier runs.

## Run 03 — Logistic regression with log1p areas

- Run `uv run --locked python -m assignment_4.run_experiment --config "assignment_4/experiments/03_logistic_log_areas.json"` after Run 01.
- Run 03 compares directly with Run 01 and uses the same eight `C` values. For building floor area and lot area, impute missing values with the training median, apply `log1p`, then scale. All other feature processing is the same as in Run 01.

## Run 04 — Logistic regression without lot area

- Run `uv run --locked python -m assignment_4.run_experiment --config "assignment_4/experiments/04_logistic_no_lot_area.json"` after Run 01.
- Run 04 compares directly with Run 01. Only `lot_area` is removed. The remaining features keep Run 01 preprocessing and the search uses the same eight `C` values.

## Run 03 development review

- Run `uv run --locked --with matplotlib python -B -m assignment_4.review_run03` after Run 03. Matplotlib is attached for this command and stays outside the project lockfile.
- The review fits the selected settings once per fold. It saves March–June predictions in the ignored `data/processed/run03_oof.csv` and saves the metrics and calibration plot beside the Run 03 result.

## Final holdout evaluation

Historical record only. The evaluation is complete. Do not repeat it. The commands below and the Part 4 analysis used local files excluded from publication. Read the [saved scores](experiments/03_logistic_log_areas.holdout.json) and [analysis](experiments/03_logistic_log_areas.analysis.json) instead.

- After approval for final evaluation, build with `uv run --locked python -B -m assignment_4.build_final_dataset`. It verifies the course counts and exact development CSV before saving the full-year file and its verification report under `data/processed/`.
- The one-time scoring command was `uv run --locked --with matplotlib python -B -m assignment_4.evaluate_holdout`. It verifies the frozen files and writes predictions to `data/processed/run03_holdout_predictions.csv`.
- Regenerate scores and the plot from those saved predictions with `uv run --locked --with matplotlib python -B -m assignment_4.evaluate_holdout --report-only`. This command does not load or score the model.

## Part 4 analysis

- Run `uv run --locked python -B -m assignment_4.analyze_results`. It verifies the frozen files and saved holdout predictions, then writes the coefficients, Jewel Avenue contributions, and PSI calculations to `experiments/03_logistic_log_areas.analysis.json`.
- Run `uv run --locked python -B -m unittest assignment_4.test_pipeline` for the data pipeline checks. The analysis uses the development example for the local explanation and reads saved outcomes for drift.

## Model handoff

- Use the [pipeline](artifacts/queens-2025-run03-v1.joblib), [metadata](artifacts/queens-2025-run03-v1.metadata.json), and [freeze configuration](experiments/03_logistic_log_areas.freeze.json). Keep `features.py` and `run_experiment.py` importable. The saved preprocessor references the categorical helper in `run_experiment.py`.
- Use Python 3.14.6 and the repository’s `pyproject.toml` and `uv.lock`. The metadata records scikit-learn 1.10.0, SciPy 1.18.1, NumPy 2.5.5, pandas 3.1.2, joblib 1.6.0, and openpyxl 3.1.5. The feature function itself uses only the standard library.
- Use the [Jewel Avenue example](artifacts/jewel_avenue_example.json) to check A5 parity. Require exact matches for names, order, types, class, and non-floating-point values. Compare floating-point features and probability with absolute tolerance `1e-12` and relative tolerance `0`.
- The standalone check, fresh-process parity check, and all 25 tests passed. The model hash before and after matched the metadata.

### Verification commands

Run from the repository root:

```powershell
uv run --locked python -B -S -c "import json; from pathlib import Path; from assignment_4.features import extract_features; e = json.loads(Path('assignment_4/artifacts/jewel_avenue_example.json').read_text(encoding='utf-8')); a = extract_features(e['raw_pluto_inputs'], e['proposed_sale_date']); assert list(a) == e['feature_order'] and a == e['extracted_features']; print(a)"
uv run --locked python -B -m unittest -v assignment_4.test_experiment.HandoffTests
uv run --locked python -B -m unittest discover -s assignment_4 -p "test_*.py" -v
Get-FileHash -Algorithm SHA256 -LiteralPath assignment_4/artifacts/queens-2025-run03-v1.joblib
```
