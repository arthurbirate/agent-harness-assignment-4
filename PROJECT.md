# Queens residential sales prediction

**Current work.** [Assignment 3](A3.md) was submitted. [Assignment 4](docs/assignments/A4.md) implementation is complete and publication is pending. [Assignment 5](docs/assignments/A5.md) has not started.

A Queens listing agent uses the estimated chance and class to decide whether to investigate pricing above the recent eligible-sale median in the property's ZIP. The request contains the Queens property address and proposed sale date. Class 1 means above the median. Class 0 means at or below it. See the [glossary](GLOSSARY.md) for eligibility, comparison dates, and labels.

## Approved decisions

| Decision | Summary |
| --- | --- |
| [Harness](A3.md#part-1--harness) | Use the entry file, assignment routes, glossary, and Queens label review skill. Verify changes and test routing from a fresh session. |
| [Framing](A3.md#part-2--framing) | Return a class and probability. Use one row per distinct eligible sale. Keep genuine repeat sales and deduplicate confirmed copies. |
| [Models and benchmark](A3.md#models-and-benchmark) | Compare regularized logistic regression and random forest with a training-prior dummy classifier. |
| [Preprocessing](A3.md#preprocessing) and [class balance](A3.md#class-balance) | Fit transformations within the training fold. Start with the natural class mix. |
| [Outliers](A3.md#outliers) | Review invalid codes and unusual sizes. Keep valid extremes. |
| [Validation and holdout](A3.md#validation-and-holdout) | Use four expanding calendar folds and preserve natural class shares. Check distributions, missing rates, class shares, and PSI. |
| [Feature selection](A3.md#feature-engineering-and-selection) | Review overlap with correlations and VIF. Start without PCA. |
| [Tuning](A3.md#hyperparameter-tuning) | Use fixed-seed random search, eight logistic and sixteen forest candidates, with one manual refit. |
| [Metrics](A3.md#metrics) | Use mean monthly Brier loss as the primary score. Check ranking, calibration, and threshold-based errors separately. |
| [Drift and explanations](A3.md#drift-and-explainability) | Monitor input changes and mature outcomes. Use logistic contributions or forest importance and TreeSHAP. Investigate changes and get approval before recalibration or retraining. |
| [Initial features](A3.md#part-4--approved-initial-features) | Use building age, building type, ZIP, unit count, building floor area, and lot area. Mask shared A8 measurements. Use raw identifiers for lookup only and exclude actual sale price. |

## Development and final holdout

Use January–June 2025 for development. Train on January–February to validate March, then expand the training window one month at a time through June validation. Freeze model selection, calibration, and the decision threshold before the final July–December evaluation.

## Local data setup

1. Create `data/raw/` in the repository root.
2. Save the Queens Excel files as `2024_queens.xlsx` and `2025_queens.xlsx`. Use the 2024 file for comparison history and the 2025 file for eligible candidate sales and prior comparisons. [2024 workbook](https://home4.nyc.gov/assets/finance/downloads/pdf/rolling_sales/annualized-sales/2024/2024_queens.xlsx) · [2025 workbook](https://home4.nyc.gov/assets/finance/downloads/pdf/rolling_sales/annualized-sales/2025/2025_queens.xlsx) · [NYC annualized sales index](https://www.nyc.gov/site/finance/property/property-annualized-sales-update.page)
3. Download and extract PLUTO **24v2**. Place `pluto_24v2.csv`, `pluto_datadictionary.pdf`, and `pluto_readme.pdf` in `data/raw/`. Use the CSV for ZIP and property features, joined on borough, block, and lot. [NYC Planning 24v2 archive](https://s-media.nyc.gov/agencies/dcp/assets/files/zip/data-tools/bytes/pluto/nyc_pluto_24v2_csv.zip) · [PLUTO field reference](https://github.com/NYCPlanning/data-engineering-doc/blob/master/products/pluto.md)

## Project requirements

- **A3.** Build and test the harness, define the prediction task, justify the nine research decisions with development evidence, and verify at least five features from an address and proposed sale date. Use A3.md to explain decisions and why unavailable inputs would leak information.
- **A4.** Implement the verified data and training workflow, tune and compare models, and evaluate the frozen choice on the final holdout.
- **A5.** Deploy the selected pipeline through FastAPI. Verify feature parity, request handling, and the agreed monitoring and explanations.
- **A3 submission.** Prepare the public harness and Parts 1–4 notes. Prepare a demonstration of up to ten minutes with screen, voice, and face. Show the walk test and explain the decisions and features in your own words.
