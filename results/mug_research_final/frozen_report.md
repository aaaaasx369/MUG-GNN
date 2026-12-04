# MUG-GNN Frozen Synthetic Benchmark Report

## Scope
First Unsupported Mutation Localization on synthetic provenance DAGs.
Frozen predictions only; no retraining or test-based model selection.

## Main results
| domain | method | cases | families | exact | f1 | top3_recall |
| --- | --- | --- | --- | --- | --- | --- |
| id_test | M0 | 1575 | 45 | 0.57143 | 0.57143 | 1.00000 |
| id_test | M1 | 1575 | 45 | 0.57143 | 0.57143 | 1.00000 |
| id_test | M2 | 1575 | 45 | 0.57143 | 0.57143 | 1.00000 |
| id_test | M3 | 1575 | 45 | 0.61905 | 0.61905 | 1.00000 |
| id_test | M3E | 1575 | 45 | 0.70032 | 0.70032 | 1.00000 |
| id_test | M3R | 1575 | 45 | 0.62730 | 0.62730 | 1.00000 |
| multi_heldout | M0 | 2160 | 48 | 0.33333 | 0.66667 | 1.00000 |
| multi_heldout | M1 | 2160 | 48 | 0.40324 | 0.70162 | 1.00000 |
| multi_heldout | M2 | 2160 | 48 | 0.40139 | 0.70069 | 1.00000 |
| multi_heldout | M3 | 2160 | 48 | 0.50926 | 0.75463 | 1.00000 |
| multi_heldout | M3E | 2160 | 48 | 0.55370 | 0.77685 | 1.00000 |
| multi_heldout | M3R | 2160 | 48 | 0.53981 | 0.76991 | 1.00000 |
| single_ood | M0 | 4950 | 110 | 0.33273 | 0.33354 | 1.00000 |
| single_ood | M1 | 4950 | 110 | 0.37475 | 0.38013 | 1.00000 |
| single_ood | M2 | 4950 | 110 | 0.37576 | 0.37980 | 1.00000 |
| single_ood | M3 | 4950 | 110 | 0.42889 | 0.43993 | 1.00000 |
| single_ood | M3E | 4950 | 110 | 0.44929 | 0.50411 | 1.00000 |
| single_ood | M3R | 4950 | 110 | 0.43818 | 0.44316 | 1.00000 |

## Informative / Missing / Corrupted
| domain | condition | method | cases | families | exact | f1 | top3_recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| id_test | corrupted | M0 | 450 | 45 | 0.50000 | 0.50000 | 1.00000 |
| id_test | corrupted | M1 | 450 | 45 | 0.23333 | 0.23333 | 1.00000 |
| id_test | corrupted | M2 | 450 | 45 | 0.23333 | 0.23333 | 1.00000 |
| id_test | corrupted | M3 | 450 | 45 | 0.23556 | 0.23556 | 1.00000 |
| id_test | corrupted | M3E | 450 | 45 | 0.57111 | 0.57111 | 1.00000 |
| id_test | corrupted | M3R | 450 | 45 | 0.25333 | 0.25333 | 1.00000 |
| id_test | informative | M0 | 450 | 45 | 0.50000 | 0.50000 | 1.00000 |
| id_test | informative | M1 | 450 | 45 | 0.76667 | 0.76667 | 1.00000 |
| id_test | informative | M2 | 450 | 45 | 0.76667 | 0.76667 | 1.00000 |
| id_test | informative | M3 | 450 | 45 | 0.76667 | 0.76667 | 1.00000 |
| id_test | informative | M3E | 450 | 45 | 0.72667 | 0.72667 | 1.00000 |
| id_test | informative | M3R | 450 | 45 | 0.76667 | 0.76667 | 1.00000 |
| id_test | missing | M0 | 450 | 45 | 0.50000 | 0.50000 | 1.00000 |
| id_test | missing | M1 | 450 | 45 | 0.50000 | 0.50000 | 1.00000 |
| id_test | missing | M2 | 450 | 45 | 0.50000 | 0.50000 | 1.00000 |
| id_test | missing | M3 | 450 | 45 | 0.66444 | 0.66444 | 1.00000 |
| id_test | missing | M3E | 450 | 45 | 0.65333 | 0.65333 | 1.00000 |
| id_test | missing | M3R | 450 | 45 | 0.67556 | 0.67556 | 1.00000 |
| id_test | uninformative | M0 | 225 | 45 | 1.00000 | 1.00000 | 1.00000 |
| id_test | uninformative | M1 | 225 | 45 | 1.00000 | 1.00000 | 1.00000 |
| id_test | uninformative | M2 | 225 | 45 | 1.00000 | 1.00000 | 1.00000 |
| id_test | uninformative | M3 | 225 | 45 | 1.00000 | 1.00000 | 1.00000 |
| id_test | uninformative | M3E | 225 | 45 | 1.00000 | 1.00000 | 1.00000 |
| id_test | uninformative | M3R | 225 | 45 | 1.00000 | 1.00000 | 1.00000 |
| multi_heldout | corrupted | M0 | 720 | 48 | 0.33333 | 0.66667 | 1.00000 |
| multi_heldout | corrupted | M1 | 720 | 48 | 0.13333 | 0.56667 | 1.00000 |
| multi_heldout | corrupted | M2 | 720 | 48 | 0.12083 | 0.56042 | 1.00000 |
| multi_heldout | corrupted | M3 | 720 | 48 | 0.23472 | 0.61736 | 1.00000 |
| multi_heldout | corrupted | M3E | 720 | 48 | 0.46667 | 0.73333 | 1.00000 |
| multi_heldout | corrupted | M3R | 720 | 48 | 0.28611 | 0.64306 | 1.00000 |
| multi_heldout | informative | M0 | 720 | 48 | 0.33333 | 0.66667 | 1.00000 |
| multi_heldout | informative | M1 | 720 | 48 | 0.74306 | 0.87153 | 1.00000 |
| multi_heldout | informative | M2 | 720 | 48 | 0.75000 | 0.87500 | 1.00000 |
| multi_heldout | informative | M3 | 720 | 48 | 0.74722 | 0.87361 | 1.00000 |
| multi_heldout | informative | M3E | 720 | 48 | 0.64444 | 0.82222 | 1.00000 |
| multi_heldout | informative | M3R | 720 | 48 | 0.74861 | 0.87431 | 1.00000 |
| multi_heldout | missing | M0 | 720 | 48 | 0.33333 | 0.66667 | 1.00000 |
| multi_heldout | missing | M1 | 720 | 48 | 0.33333 | 0.66667 | 1.00000 |
| multi_heldout | missing | M2 | 720 | 48 | 0.33333 | 0.66667 | 1.00000 |
| multi_heldout | missing | M3 | 720 | 48 | 0.54583 | 0.77292 | 1.00000 |
| multi_heldout | missing | M3E | 720 | 48 | 0.55000 | 0.77500 | 1.00000 |
| multi_heldout | missing | M3R | 720 | 48 | 0.58472 | 0.79236 | 1.00000 |
| single_ood | corrupted | M0 | 1650 | 110 | 0.33273 | 0.33354 | 1.00000 |
| single_ood | corrupted | M1 | 1650 | 110 | 0.19091 | 0.19899 | 1.00000 |
| single_ood | corrupted | M2 | 1650 | 110 | 0.19273 | 0.19838 | 1.00000 |
| single_ood | corrupted | M3 | 1650 | 110 | 0.18727 | 0.20020 | 1.00000 |
| single_ood | corrupted | M3E | 1650 | 110 | 0.39576 | 0.45111 | 1.00000 |
| single_ood | corrupted | M3R | 1650 | 110 | 0.21030 | 0.21515 | 1.00000 |
| single_ood | informative | M0 | 1650 | 110 | 0.33273 | 0.33354 | 1.00000 |
| single_ood | informative | M1 | 1650 | 110 | 0.60000 | 0.60808 | 1.00000 |
| single_ood | informative | M2 | 1650 | 110 | 0.60182 | 0.60747 | 1.00000 |
| single_ood | informative | M3 | 1650 | 110 | 0.59515 | 0.61010 | 1.00000 |
| single_ood | informative | M3E | 1650 | 110 | 0.51030 | 0.57091 | 1.00000 |
| single_ood | informative | M3R | 1650 | 110 | 0.60000 | 0.60525 | 1.00000 |
| single_ood | missing | M0 | 1650 | 110 | 0.33273 | 0.33354 | 1.00000 |
| single_ood | missing | M1 | 1650 | 110 | 0.33333 | 0.33333 | 1.00000 |
| single_ood | missing | M2 | 1650 | 110 | 0.33273 | 0.33354 | 1.00000 |
| single_ood | missing | M3 | 1650 | 110 | 0.50424 | 0.50949 | 1.00000 |
| single_ood | missing | M3E | 1650 | 110 | 0.44182 | 0.49030 | 1.00000 |
| single_ood | missing | M3R | 1650 | 110 | 0.50424 | 0.50909 | 1.00000 |

## Predicted origin-count accuracy
| domain | method | count_accuracy | cases |
| --- | --- | --- | --- |
| id_test | M0 | 1.00000 | 1575 |
| id_test | M1 | 1.00000 | 1575 |
| id_test | M2 | 1.00000 | 1575 |
| id_test | M3 | 1.00000 | 1575 |
| id_test | M3E | 1.00000 | 1575 |
| id_test | M3R | 1.00000 | 1575 |
| multi_heldout | M0 | 1.00000 | 2160 |
| multi_heldout | M1 | 1.00000 | 2160 |
| multi_heldout | M2 | 1.00000 | 2160 |
| multi_heldout | M3 | 1.00000 | 2160 |
| multi_heldout | M3E | 1.00000 | 2160 |
| multi_heldout | M3R | 1.00000 | 2160 |
| single_ood | M0 | 0.99818 | 4950 |
| single_ood | M1 | 0.98788 | 4950 |
| single_ood | M2 | 0.99091 | 4950 |
| single_ood | M3 | 0.97535 | 4950 |
| single_ood | M3E | 0.89758 | 4950 |
| single_ood | M3R | 0.98990 | 4950 |

## M3E condition-specific paired family bootstrap
| domain | condition | baseline | delta_exact | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- |
| id_test | informative | M0 | 0.22667 | 0.16222 | 0.29556 |
| id_test | missing | M0 | 0.15333 | 0.10444 | 0.20222 |
| id_test | corrupted | M0 | 0.07111 | 0.02667 | 0.12000 |
| id_test | uninformative | M0 | 0.00000 | 0.00000 | 0.00000 |
| id_test | informative | M3R | -0.04000 | -0.06444 | -0.02000 |
| id_test | missing | M3R | -0.02222 | -0.03778 | -0.00889 |
| id_test | corrupted | M3R | 0.31778 | 0.22444 | 0.41333 |
| id_test | uninformative | M3R | 0.00000 | 0.00000 | 0.00000 |
| multi_heldout | informative | M0 | 0.31111 | 0.27361 | 0.34861 |
| multi_heldout | missing | M0 | 0.21667 | 0.18611 | 0.24722 |
| multi_heldout | corrupted | M0 | 0.13333 | 0.10274 | 0.16806 |
| multi_heldout | informative | M3R | -0.10417 | -0.11806 | -0.09028 |
| multi_heldout | missing | M3R | -0.03472 | -0.05833 | -0.01385 |
| multi_heldout | corrupted | M3R | 0.18056 | 0.13472 | 0.22778 |
| single_ood | informative | M0 | 0.17758 | 0.12848 | 0.22850 |
| single_ood | missing | M0 | 0.10909 | 0.07333 | 0.14545 |
| single_ood | corrupted | M0 | 0.06303 | 0.03333 | 0.09515 |
| single_ood | informative | M3R | -0.08970 | -0.11636 | -0.06667 |
| single_ood | missing | M3R | -0.06242 | -0.08303 | -0.04485 |
| single_ood | corrupted | M3R | 0.18545 | 0.13394 | 0.23818 |

## Failure audit
- M3E incorrect records: 4162
- Corrupted incorrect records: 1574
- Records are correlated across seeds and repeated family cases.
- Case-level CSVs are for analysis, not independent-sample inference.

## Limits on interpretation
- Synthetic provenance does not establish real semantic entailment.
- Candidate graph and witness channels are part of the benchmark.
- Removing all structure also removes candidate/witness information.
- Corrupted gains coexist with informative/missing trade-offs.
- A confidence interval excluding zero is not proof of general real-world validity.

## Reproducibility
All available source/checkpoint/input SHA-256 values are recorded
in frozen_manifest.json.
