# Dataset detector benchmark

Synthetic, deterministic cases for the dataset-level checks. Times are wall-clock on the machine that generated this file.

## Metrics

| Metric | Value |
|---|---:|
| Cases | 13 |
| Leaky / clean | 10 / 3 |
| Precision | 1.00 |
| Recall | 1.00 |
| F1 | 1.00 |
| True positives | 10 |
| False positives | 0 |
| True negatives | 3 |
| False negatives | 0 |
| Total runtime | 272 ms |
| Median case | 6 ms |
| Slowest case | 66 ms |

## Cases

| Case | Category | Leaky | Flagged | Findings | ms |
|---|---|:---:|:---:|---|---:|
| clean numeric frame | clean | no | no | - | 65.7 |
| target copied into a feature | target | yes | yes | target_leakage | 59.3 |
| identifier column | identifier | yes | yes | id_like | 58.4 |
| high-cardinality categorical target encoding | categorical | yes | yes | categorical_target_leakage | 36.6 |
| identical feature rows with conflicting labels | duplicates | yes | yes | feature_overlap | 10.0 |
| case/whitespace near duplicates | duplicates | yes | yes | near_duplicate_overlap | 5.8 |
| exact rows in both splits | duplicates | yes | yes | split_overlap | 1.6 |
| disjoint splits | clean | no | no | - | 2.8 |
| entity repeated across rows | group | yes | yes | group_leakage_risk | 0.7 |
| entity in both splits | group | yes | yes | group_overlap | 0.3 |
| future rows before earlier rows | temporal | yes | yes | temporal_leakage | 1.1 |
| chronological split | temporal | no | no | - | 0.6 |
| target reconstructed from two features | target | yes | yes | target_composition | 29.2 |

## Misclassified cases

- none

## Caveats

These are hand-written synthetic controls, not a sample of real datasets. They guard against regressions and make runtime visible; they do not establish real-world precision or recall.
