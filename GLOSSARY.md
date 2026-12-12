# Queens sales glossary

| Term | Meaning |
| --- | --- |
| PLUTO lot | A property record in the city's PLUTO data. Borough, block, and lot together identify the lot for the sales join. |
| Eligible sale | A Queens sale in building class categories 01–03, priced at $10,000 or more, with a matched PLUTO lot and a valid PLUTO ZIP code. |
| Candidate sale | An eligible 2025 Queens sale being considered for a target label. |
| Comparison sale | An eligible sale in the same PLUTO ZIP during the 12 months before the candidate sale, ending the day before it. Eligible 2024 sales can supply history. |
| Comparison median | The middle price of the comparison sales, or the average of the two middle prices when the count is even. |
| Target label | The answer for an eligible candidate sale with at least 20 comparison sales. Class 1 means the price is above the median. Class 0 means it is equal to or below the median. Skip the label with fewer than 20 comparisons. |
| Proposed sale date | The date supplied with a prediction request. It determines which information can be used for that prediction. |
| Development set | Queens sales used for model development, selection, and tuning. See the [development period](PROJECT.md#development-and-final-holdout). |
| Final holdout | Queens sales reserved for final model evaluation after model selection and tuning. See the [holdout period](PROJECT.md#development-and-final-holdout). |
| Data leakage | Using information that would be unavailable when making a prediction, or letting information from the final holdout influence model development. |
