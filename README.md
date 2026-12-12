# Queens residential sales classifier

Predict whether a Queens residential property will sell above the median of recent eligible sales in its ZIP code.

- [Project brief](PROJECT.md) covers the current work, prediction inputs, and datasets.
- [Agent instructions](AGENTS.md) explain how to work in the repository and link to the A3, A4, and A5 routes.
- [Glossary](GLOSSARY.md) defines the sales and labeling terms.
- [Project requirements](PROJECT.md#project-requirements) summarize the assignment stages. [A3 submission notes](A3.md) record decisions and evidence.
- [Assignment 4 results](A4.md) cover model selection, the one-time holdout evaluation and the handoff. See the [workspace guide](assignment_4/README.md) for implementation details.

## Setup

Use PowerShell, Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). Open the repository root. Install the Python version recorded in the [model metadata](assignment_4/artifacts/queens-2025-run03-v1.metadata.json) and the dependencies from `uv.lock`.

```powershell
uv python install 3.14.6
uv sync --locked --python 3.14.6
```

## Tests and saved model handoff

These checks need no raw data. Only load a trusted joblib file. The full suite includes the Jewel Avenue test, which checks the model hash, feature order, probability and class. The last command runs that test separately.

```powershell
uv run --locked python -B -m unittest discover -s assignment_4 -p "test_*.py" -v
uv run --locked python -B -S -c "from assignment_4.features import extract_features; print(extract_features.__name__)"
Get-Content assignment_4/artifacts/queens-2025-run03-v1.metadata.json
Get-Content assignment_4/artifacts/jewel_avenue_example.json
uv run --locked python -B -m unittest -v assignment_4.test_experiment.HandoffTests
```

Expect 25 passing tests and a Jewel Avenue probability of 83.07% for class 1 at a 0.50 threshold. The [workspace guide](assignment_4/README.md#verification-commands) also checks the extracted values without third-party packages.

## Development data

Download the NYC Department of Finance [2024 Queens workbook](https://home4.nyc.gov/assets/finance/downloads/pdf/rolling_sales/annualized-sales/2024/2024_queens.xlsx) and [2025 Queens workbook](https://home4.nyc.gov/assets/finance/downloads/pdf/rolling_sales/annualized-sales/2025/2025_queens.xlsx). Extract the CSV from NYC Planning's [PLUTO 24v2 archive](https://s-media.nyc.gov/agencies/dcp/assets/files/zip/data-tools/bytes/pluto/nyc_pluto_24v2_csv.zip). Keep these files local.

```text
data/
  raw/
    2024_queens.xlsx
    2025_queens.xlsx
    pluto_24v2.csv
  processed/
    development.csv   (created by the pipeline)
```

Rebuild January through June 2025 from the raw files. This replaces the local development CSV. Expect 3,750 sales and 54.13% class 1.

```powershell
uv run --locked python -B -m assignment_4.build_dataset
```

## Reproduce the development experiments

Optional. Run in order after the rebuild. These commands fit development models and replace the five result files, including timing information. Preserve the originals before rerunning. They leave the frozen model and holdout untouched.

```powershell
uv run --locked python -m assignment_4.run_experiment --config "assignment_4/experiments/00_prior.json"
uv run --locked python -m assignment_4.run_experiment --config "assignment_4/experiments/01_logistic.json"
uv run --locked python -m assignment_4.run_experiment --config "assignment_4/experiments/02_random_forest.json"
uv run --locked python -m assignment_4.run_experiment --config "assignment_4/experiments/03_logistic_log_areas.json"
uv run --locked python -m assignment_4.run_experiment --config "assignment_4/experiments/04_logistic_no_lot_area.json"
```

Run 03 had the lowest mean monthly Brier loss (0.19374). Read the saved July through December scores without repeating the final evaluation.

```powershell
(Get-Content assignment_4/experiments/03_logistic_log_areas.holdout.json -Raw | ConvertFrom-Json).model
```
