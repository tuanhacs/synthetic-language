# Reversed UD Path-QA Results — Cross-Region, Five Seeds

## Experiment

- Graph: 6×6. Queries: 2–6 waypoints; segment length 2–14 vertices; repeats allowed. No CoT or noise.
- Encoding: UD; each codeword in `hard_ud_codebook_200.json` reversed individually, preserving word-array order. No query, waypoint or path reversal. Assignment: disjoint; 1–4 codewords per vertex.
- Task: cross-region. Train/validation use upper rows 1–4 and lower rows 3–6; test queries start/end in opposite outer regions. Each model is trained independently.
- Model: base; `d_model=512`, `n_layers=10`, `n_heads=8`. Batch size 48; AdamW; peak LR 0.0003; warmup 100 steps.
- Maximum 50,000 steps;
- Training seeds: 0, 1, 2, 3, 4. Data/encoding seeds: 0. Evaluation seed: 0; 1,000 samples per run, temperature 1.0, generation batch 512; best-validation checkpoints.
- Training budgets: 1.6M, 1.8M, 2M, 2.2M, 2.4M query-pair occurrences. An L-waypoint sample contributes L−1 pairs; these are not unique pair counts or numbers of examples.
- Shared latent pool and nested training subsets; fixed validation/test budgets of 100k query-pair occurrences each per task. Saved selection hashes match across training seeds at each budget.
- Verified 25/25 training and evaluation completion markers and complete saved error statistics. No evaluation was rerun.

Values are percentages expressed as **mean ± sample standard deviation across training seeds (ddof=1)**. Conditional percentages are calculated within each seed, then averaged unweighted over eligible seeds. A singleton has no estimated SD; `n/a` means no defined observations, not zero.

## 1. Overall test results

Denominator: all 1,000 evaluation samples per run.

| Training pairs | Decodable | Valid walk | Semantic success | Full success + EOS |
|---|---|---|---|---|
| 1.6M | 72.24 ± 10.92 | 70.54 ± 12.12 | 24.18 ± 16.84 | 24.18 ± 16.84 |
| 1.8M | 69.16 ± 7.48 | 67.52 ± 7.51 | 23.02 ± 16.19 | 23.02 ± 16.19 |
| 2M | 86.84 ± 8.63 | 85.74 ± 9.55 | 20.08 ± 11.29 | 20.08 ± 11.29 |
| 2.2M | 79.98 ± 10.41 | 79.14 ± 10.30 | 17.06 ± 7.47 | 17.06 ± 7.47 |
| 2.4M | 63.54 ± 11.64 | 62.52 ± 10.81 | 22.72 ± 7.03 | 22.72 ± 7.03 |

## 2. Other overall checks

Denominator: all evaluated samples. Repeats are allowed, so simple-path compliance is not required for semantic success.

| Training pairs | Correct start | Correct end | Waypoints in order | Terminated with EOS |
|---|---|---|---|---|
| 1.6M | 70.26 ± 11.99 | 39.08 ± 21.81 | 24.18 ± 16.84 | 76.58 ± 11.39 |
| 1.8M | 67.36 ± 7.60 | 35.88 ± 19.92 | 23.02 ± 16.19 | 70.80 ± 7.88 |
| 2M | 85.56 ± 9.57 | 34.70 ± 15.33 | 20.08 ± 11.29 | 90.52 ± 5.99 |
| 2.2M | 78.66 ± 9.88 | 29.52 ± 10.56 | 17.06 ± 7.47 | 81.40 ± 11.46 |
| 2.4M | 62.30 ± 10.68 | 36.66 ± 9.71 | 22.72 ± 7.03 | 67.82 ± 18.01 |

## 3. Errors among valid walks

Denominator: valid-walk samples within each eligible seed. Wrong-start and wrong-end errors can overlap. Intermediate-waypoint failure requires correct endpoints but failure to satisfy the query waypoint sequence in order and with sufficient occurrences. Zero-denominator seeds are excluded.

| Training pairs | Eligible seeds | Wrong start | Wrong end | Intermediate-waypoint failure, correct endpoints | Semantic success among valid walks |
|---|---|---|---|---|---|
| 1.6M | 0, 1, 2, 3, 4 | 0.38 ± 0.17 | 45.34 ± 25.05 | 20.88 ± 6.70 | 33.40 ± 19.37 |
| 1.8M | 0, 1, 2, 3, 4 | 0.25 ± 0.31 | 47.17 ± 28.82 | 18.61 ± 5.94 | 33.97 ± 24.16 |
| 2M | 0, 1, 2, 3, 4 | 0.21 ± 0.06 | 57.96 ± 21.79 | 17.41 ± 7.36 | 24.45 ± 15.82 |
| 2.2M | 0, 1, 2, 3, 4 | 0.56 ± 0.82 | 62.43 ± 13.11 | 15.19 ± 4.92 | 21.85 ± 9.85 |
| 2.4M | 0, 1, 2, 3, 4 | 0.33 ± 0.36 | 39.13 ± 20.65 | 22.35 ± 5.78 | 38.19 ± 15.89 |

## 4. Decodable answers with invalid graph edges

Percentage denominator: all samples within each run. Counts below are pooled across the reported seeds; percentages are averaged across seeds.

| Training pairs | Invalid-walk percentage | Invalid walks | First edge localized | Unlocalized |
|---|---|---|---|---|
| 1.6M | 1.70 ± 2.87 | 85 | 85 | 0 |
| 1.8M | 1.64 ± 1.81 | 82 | 82 | 0 |
| 2M | 1.10 ± 1.96 | 55 | 55 | 0 |
| 2.2M | 0.84 ± 1.00 | 42 | 42 | 0 |
| 2.4M | 1.02 ± 1.35 | 51 | 51 | 0 |

Total: **315 invalid walks; 315 localized; 0 unlocalized**.

## 5. Location of the first invalid edge

Scan the decoded vertex sequence left to right and record its first non-edge. `a→b` denotes source and destination **rows**, numbered 1–6, not vertex IDs. All **36 ordered row pairs**, including same-row transitions, are shown.

Denominator: localized cases within each seed. Average each seed’s conditional percentages; exclude seeds with zero localized cases. An all-`n/a` column has no localized cases. Sparse tables, especially under overlap, do not describe unlocalized errors.

| Training pairs | Eligible seeds | Localized cases |
|---|---|---|
| 1.6M | 0, 1, 2, 3 | 85 |
| 1.8M | 1, 2, 3, 4 | 82 |
| 2M | 0, 1, 2, 3 | 55 |
| 2.2M | 0, 2, 3 | 42 |
| 2.4M | 0, 1, 2, 3, 4 | 51 |

| Source row → destination row | 1.6M | 1.8M | 2M | 2.2M | 2.4M |
|---|---|---|---|---|---|
| 1→1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1→2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1→3 | 0.00 ± 0.00 | 0.54 ± 1.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 11.43 ± 25.56 |
| 1→4 | 0.00 ± 0.00 | 12.65 ± 15.38 | 7.07 ± 14.13 | 0.00 ± 0.00 | 6.76 ± 10.89 |
| 1→5 | 13.42 ± 19.42 | 16.74 ± 19.54 | 24.73 ± 20.42 | 5.56 ± 9.62 | 19.12 ± 32.49 |
| 1→6 | 20.81 ± 15.86 | 13.67 ± 11.54 | 10.05 ± 12.28 | 19.44 ± 4.81 | 4.12 ± 9.21 |
| 2→1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 2.86 ± 6.39 |
| 2→2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2→3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2→4 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2→5 | 3.86 ± 5.92 | 2.17 ± 4.35 | 0.00 ± 0.00 | 5.56 ± 9.62 | 0.59 ± 1.32 |
| 2→6 | 6.62 ± 12.27 | 2.17 ± 4.35 | 1.09 ± 2.17 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3→1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3→2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3→3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3→4 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3→5 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 20.00 ± 44.72 |
| 3→6 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 4→1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 2.78 ± 4.81 | 0.00 ± 0.00 |
| 4→2 | 6.25 ± 12.50 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 4→3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 4→4 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 4→5 | 12.50 ± 25.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 4→6 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 5→1 | 11.47 ± 19.22 | 14.38 ± 7.00 | 0.54 ± 1.09 | 25.00 ± 22.05 | 17.24 ± 17.61 |
| 5→2 | 5.37 ± 9.78 | 2.82 ± 4.31 | 0.00 ± 0.00 | 1.39 ± 2.41 | 2.94 ± 6.58 |
| 5→3 | 3.49 ± 6.04 | 0.54 ± 1.09 | 32.88 ± 45.98 | 20.83 ± 23.20 | 0.00 ± 0.00 |
| 5→4 | 3.12 ± 6.25 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 5→5 | 0.37 ± 0.74 | 1.25 ± 2.50 | 0.00 ± 0.00 | 5.56 ± 9.62 | 0.59 ± 1.32 |
| 5→6 | 0.00 ± 0.00 | 0.00 ± 0.00 | 6.25 ± 12.50 | 0.00 ± 0.00 | 0.59 ± 1.32 |
| 6→1 | 3.86 ± 5.92 | 5.54 ± 9.69 | 6.79 ± 12.18 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 6→2 | 0.00 ± 0.00 | 9.63 ± 17.85 | 7.34 ± 11.95 | 1.39 ± 2.41 | 0.59 ± 1.32 |
| 6→3 | 8.12 ± 9.87 | 2.88 ± 3.38 | 3.26 ± 6.52 | 12.50 ± 11.02 | 8.59 ± 17.61 |
| 6→4 | 0.74 ± 1.47 | 5.00 ± 10.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 6→5 | 0.00 ± 0.00 | 10.00 ± 20.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 4.00 ± 8.94 |
| 6→6 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.59 ± 1.32 |

## 6. Individual-seed results

### Semantic success

| Training pairs | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|---|---|
| 1.6M | 52.60 | 22.30 | 9.80 | 13.50 | 22.70 |
| 1.8M | 34.80 | 10.80 | 45.60 | 10.40 | 13.50 |
| 2M | 38.80 | 14.80 | 9.40 | 16.10 | 21.30 |
| 2.2M | 28.40 | 8.60 | 12.80 | 16.40 | 19.10 |
| 2.4M | 27.10 | 13.10 | 25.30 | 17.90 | 30.20 |

### Decodable

| Training pairs | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|---|---|
| 1.6M | 83.10 | 69.20 | 64.70 | 84.20 | 60.00 |
| 1.8M | 76.70 | 58.80 | 64.40 | 75.00 | 70.90 |
| 2M | 76.20 | 92.70 | 97.00 | 80.10 | 88.20 |
| 2.2M | 77.00 | 85.00 | 63.90 | 91.60 | 82.40 |
| 2.4M | 47.00 | 75.50 | 56.30 | 68.30 | 70.60 |

## 7. Conditional cross-region semantic success

Percentages are conditional within each subgroup and seed, then averaged. Cross-segment count refers to consecutive query pairs that cross outer regions. Subgroup sizes are retained in the full source reports; rare five-cross cases have especially small denominators.

| Training pairs | Bottom → top | Top → bottom | 1 cross segment | 3 cross segments | 5 cross segments |
|---|---|---|---|---|---|
| 1.6M | 24.60 ± 16.92 | 23.76 ± 17.80 | 32.36 ± 20.14 | 5.00 ± 9.66 | 2.86 ± 6.39 |
| 1.8M | 25.96 ± 18.03 | 20.08 ± 14.36 | 31.03 ± 20.57 | 4.37 ± 6.40 | 0.00 ± 0.00 |
| 2M | 23.48 ± 13.52 | 16.68 ± 9.79 | 27.81 ± 14.62 | 1.97 ± 3.83 | 0.00 ± 0.00 |
| 2.2M | 15.00 ± 8.34 | 19.12 ± 9.25 | 23.93 ± 10.00 | 0.92 ± 1.86 | 0.00 ± 0.00 |
| 2.4M | 23.88 ± 5.30 | 21.56 ± 10.40 | 31.40 ± 9.46 | 2.39 ± 1.85 | 0.00 ± 0.00 |

## Training-data sizes

These are saved actual budgets, not estimates. Each semantic sample count and pair count is identical across training seeds at the indicated task and requested budget.

| Requested training pairs | Actual training pairs | Training examples |
|---|---|---|
| 1.6M | 1,600,001 | 510,325 |
| 1.8M | 1,800,000 | 573,767 |
| 2M | 2,000,000 | 636,949 |
| 2.2M | 2,200,001 | 700,267 |
| 2.4M | 2,400,002 | 763,148 |

## Sources

Collected read-only from `172.19.125.12:37195`, container `tuanha`, on 2026-11-24. No GPU jobs were changed. Source report SHA-256 checksums, model/data configs, codebooks, training summaries and full evaluation diagnostics are preserved in the snapshot.

- [Full source snapshot](E:/tuanha/programming/synthetic-language/recent_experiment_results_sources_20261124/ud_reversed.json)
- [Machine-readable aggregates](E:/tuanha/programming/synthetic-language/recent_experiment_results_sources_20261124/aggregated_results.json)
- [Collection manifest](E:/tuanha/programming/synthetic-language/recent_experiment_results_sources_20261124/collection_manifest.json)
