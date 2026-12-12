---
name: queens-label-review
description: Review Queens sale eligibility, comparison windows, and target labels when checking the project glossary or verifying the A4 labeling pipeline.
---

# Queens label review

Use the [project requirements](../../../PROJECT.md#project-requirements) and the
[glossary](../../../GLOSSARY.md) for the approved labeling rules. If a definition or pipeline behavior
conflicts with the instructions, report the conflict and show the evidence.

## Review the rules

1. Check sale eligibility. Require a Queens sale in building class categories
   01–03, a price of at least $10,000, and a PLUTO lot match by borough,
   block, and lot. Use the ZIP from PLUTO and require a valid ZIP.
2. Check the comparison window for each eligible 2025 candidate sale. Include
   only eligible sales in the same PLUTO ZIP during the preceding 12 months,
   through the day before the candidate sale. Eligible 2024 sales can supply
   history within the window.
3. Check the label. Skip candidates with fewer than 20 comparison sales.
   Otherwise, assign class `1` if the candidate price exceeds the comparison
   median and class `0` if it equals or falls below the median.

## Check boundary cases

| Case | Expected result |
| --- | --- |
| Sale prices are $9,999 and $10,000, with the other eligibility rules met. | Exclude $9,999. Include $10,000. |
| The category is 04, the PLUTO lot is unmatched, or the PLUTO ZIP is missing or invalid. | Exclude the sale if any of these conditions applies. |
| The candidate sale is July 1, 2025. Other sales occur on June 30, 2024, July 1, 2024, June 30, 2025, and July 1, 2025. | July 1, 2024 and June 30, 2025 can count if eligible and in the same ZIP. June 30, 2024 and July 1, 2025 are outside the window. |
| An otherwise eligible comparison sale has a different PLUTO ZIP. | Exclude it from this candidate's comparisons. |
| A candidate has 19 comparisons, then 20 in a second example. | Skip the label at 19. Calculate the median and assign a label at 20. |
| A candidate price is below, equal to, or above the median. | Below and equal are class `0`. Above is class `1`. |

## Record evidence

- In A3, review the glossary and work through the examples against the
  assignment instructions. Record the evidence in `A3.md`.
- In A4, compare expected outcomes with the pipeline's actual outputs.
  Record the checks run, relevant counts, and what passed, failed, or
  remains pending. Keep worked examples separate from dataset results.
- If an unresolved interpretation could change the labels, present the
  evidence and get project owner approval before applying a rule.

## Source attribution

Adapted from [Matt Pocock's domain-modeling skill](https://github.com/mattpocock/skills/blob/main/skills/engineering/domain-modeling/SKILL.md).
This review applies its use of precise glossary terms, concrete boundary
scenarios, and checks that project definitions agree with actual behavior.
