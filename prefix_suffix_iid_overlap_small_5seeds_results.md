# Prefix and Suffix IID Overlap Results — Small Model, Five Seeds

## Experiment

- Graph: 6×6. Queries: 2–6 waypoints; segment length 2–14 vertices; repeats allowed. No CoT or noise.
- Task: IID. Prefix/suffix encodings; `power_x=5`; 1–4 codewords per vertex. Arbitrary-overlap assignment only.
- Overlap: 12 shared codewords with support size 2–4 vertices, while queries use private codewords.
- Model: small; `d_model=384`, `n_layers=8`, `n_heads=6`. Batch size 64; AdamW; peak LR 0.0003; warmup 100 steps.
- Maximum 30,000 steps; cosine reaches minimum LR at step 20,000, then holds. Early stopping: patience 8 validation checks, minimum delta 0.0001 bits/token. Validation every 500 steps, up to 100 batches; checkpoint every 500 steps.
- Training seeds: 0, 1, 2, 3, 4. Data/encoding seeds: 0. Evaluation seed: 0; 1,000 samples per run, temperature 1.0, generation batch 512; best-validation checkpoints.
- Training budgets: 200k, 300k, 400k, 500k, 600k query-pair occurrences. An L-waypoint sample contributes L−1 pairs; these are not unique pair counts or numbers of examples.
- Shared latent pool and nested training subsets; fixed validation/test budgets of 100k query-pair occurrences each per task. Saved selection hashes match across compared encodings, assignments and training seeds at each budget.
- Verified 50/50 training and evaluation completion markers and complete saved error statistics. No evaluation was rerun.

The final scheduler marker is absent because occupancy restoration failed after all 50 experiment jobs completed. This does not indicate missing training/evaluation results.

Values are percentages expressed as **mean ± sample standard deviation across training seeds (ddof=1)**. Conditional percentages are calculated within each seed, then averaged unweighted over eligible seeds. A singleton has no estimated SD; `n/a` means no defined observations, not zero.

## 1. Overall test results

Denominator: all 1,000 evaluation samples per run.

| Condition | Training pairs | Decodable | Valid walk | Semantic success | Full success + EOS |
|---|---|---|---|---|---|
| prefix / overlap | 200k | 99.36 ± 0.17 | 99.12 ± 0.11 | 91.38 ± 4.19 | 91.38 ± 4.19 |
| prefix / overlap | 300k | 99.52 ± 0.26 | 99.40 ± 0.33 | 94.70 ± 1.10 | 94.70 ± 1.10 |
| prefix / overlap | 400k | 99.70 ± 0.14 | 99.54 ± 0.18 | 95.86 ± 2.11 | 95.86 ± 2.11 |
| prefix / overlap | 500k | 99.94 ± 0.09 | 99.84 ± 0.21 | 97.32 ± 1.00 | 97.32 ± 1.00 |
| prefix / overlap | 600k | 99.86 ± 0.05 | 99.72 ± 0.08 | 98.18 ± 0.27 | 98.18 ± 0.27 |
| suffix / overlap | 200k | 98.96 ± 0.17 | 98.74 ± 0.24 | 73.34 ± 9.60 | 73.34 ± 9.60 |
| suffix / overlap | 300k | 99.46 ± 0.23 | 99.36 ± 0.29 | 89.42 ± 3.48 | 89.42 ± 3.48 |
| suffix / overlap | 400k | 99.60 ± 0.16 | 99.48 ± 0.26 | 92.04 ± 1.81 | 92.04 ± 1.81 |
| suffix / overlap | 500k | 99.88 ± 0.22 | 99.82 ± 0.19 | 95.32 ± 2.58 | 95.32 ± 2.58 |
| suffix / overlap | 600k | 99.92 ± 0.13 | 99.88 ± 0.16 | 97.44 ± 0.92 | 97.44 ± 0.92 |

### Semantic-success comparison

| Training pairs | prefix / overlap | suffix / overlap |
|---|---|---|
| 200k | 91.38 ± 4.19 | 73.34 ± 9.60 |
| 300k | 94.70 ± 1.10 | 89.42 ± 3.48 |
| 400k | 95.86 ± 2.11 | 92.04 ± 1.81 |
| 500k | 97.32 ± 1.00 | 95.32 ± 2.58 |
| 600k | 98.18 ± 0.27 | 97.44 ± 0.92 |

## 2. Other overall checks

Denominator: all evaluated samples. Repeats are allowed, so simple-path compliance is not required for semantic success.

| Condition | Training pairs | Correct start | Correct end | Waypoints in order | Terminated with EOS |
|---|---|---|---|---|---|
| prefix / overlap | 200k | 99.08 ± 0.15 | 98.78 ± 0.30 | 91.38 ± 4.19 | 99.88 ± 0.04 |
| prefix / overlap | 300k | 99.16 ± 0.61 | 99.30 ± 0.39 | 94.70 ± 1.10 | 99.92 ± 0.04 |
| prefix / overlap | 400k | 99.50 ± 0.19 | 99.38 ± 0.23 | 95.86 ± 2.11 | 99.98 ± 0.04 |
| prefix / overlap | 500k | 99.84 ± 0.21 | 99.70 ± 0.17 | 97.32 ± 1.00 | 99.98 ± 0.04 |
| prefix / overlap | 600k | 99.72 ± 0.08 | 99.66 ± 0.11 | 98.18 ± 0.27 | 99.98 ± 0.04 |
| suffix / overlap | 200k | 97.78 ± 1.15 | 97.92 ± 0.42 | 73.34 ± 9.60 | 99.94 ± 0.09 |
| suffix / overlap | 300k | 99.22 ± 0.28 | 99.00 ± 0.41 | 89.42 ± 3.48 | 99.96 ± 0.05 |
| suffix / overlap | 400k | 99.46 ± 0.27 | 99.24 ± 0.40 | 92.04 ± 1.81 | 99.96 ± 0.09 |
| suffix / overlap | 500k | 99.78 ± 0.19 | 99.66 ± 0.23 | 95.32 ± 2.58 | 99.98 ± 0.04 |
| suffix / overlap | 600k | 99.88 ± 0.16 | 99.80 ± 0.23 | 97.44 ± 0.92 | 99.98 ± 0.04 |

## 3. Errors among valid walks

Denominator: valid-walk samples within each eligible seed. Wrong-start and wrong-end errors can overlap. Intermediate-waypoint failure requires correct endpoints but failure to satisfy the query waypoint sequence in order and with sufficient occurrences. Zero-denominator seeds are excluded.

| Condition | Training pairs | Eligible seeds | Wrong start | Wrong end | Intermediate-waypoint failure, correct endpoints | Semantic success among valid walks |
|---|---|---|---|---|---|---|
| prefix / overlap | 200k | 0, 1, 2, 3, 4 | 0.04 ± 0.06 | 0.34 ± 0.23 | 7.42 ± 4.09 | 92.19 ± 4.26 |
| prefix / overlap | 300k | 0, 1, 2, 3, 4 | 0.24 ± 0.39 | 0.10 ± 0.12 | 4.38 ± 1.43 | 95.27 ± 1.28 |
| prefix / overlap | 400k | 0, 1, 2, 3, 4 | 0.04 ± 0.09 | 0.16 ± 0.15 | 3.50 ± 2.05 | 96.30 ± 2.10 |
| prefix / overlap | 500k | 0, 1, 2, 3, 4 | 0.00 ± 0.00 | 0.14 ± 0.05 | 2.38 ± 1.01 | 97.48 ± 1.01 |
| prefix / overlap | 600k | 0, 1, 2, 3, 4 | 0.00 ± 0.00 | 0.06 ± 0.05 | 1.48 ± 0.19 | 98.46 ± 0.23 |
| suffix / overlap | 200k | 0, 1, 2, 3, 4 | 0.97 ± 1.03 | 0.83 ± 0.32 | 23.93 ± 8.84 | 74.27 ± 9.68 |
| suffix / overlap | 300k | 0, 1, 2, 3, 4 | 0.14 ± 0.11 | 0.36 ± 0.23 | 9.50 ± 3.53 | 90.00 ± 3.58 |
| suffix / overlap | 400k | 0, 1, 2, 3, 4 | 0.02 ± 0.04 | 0.24 ± 0.17 | 7.21 ± 2.10 | 92.52 ± 1.96 |
| suffix / overlap | 500k | 0, 1, 2, 3, 4 | 0.04 ± 0.09 | 0.16 ± 0.15 | 4.31 ± 2.47 | 95.49 ± 2.42 |
| suffix / overlap | 600k | 0, 1, 2, 3, 4 | 0.00 ± 0.00 | 0.08 ± 0.11 | 2.36 ± 0.96 | 97.56 ± 0.90 |

## 4. Decodable answers with invalid graph edges

Percentage denominator: all samples within each run. Counts below are pooled across the reported seeds; percentages are averaged across seeds.

| Condition | Training pairs | Invalid-walk percentage | Invalid walks | First edge localized | Unlocalized |
|---|---|---|---|---|---|
| prefix / overlap | 200k | 0.24 ± 0.09 | 12 | 0 | 12 |
| prefix / overlap | 300k | 0.12 ± 0.08 | 6 | 0 | 6 |
| prefix / overlap | 400k | 0.16 ± 0.05 | 8 | 0 | 8 |
| prefix / overlap | 500k | 0.10 ± 0.12 | 5 | 0 | 5 |
| prefix / overlap | 600k | 0.14 ± 0.09 | 7 | 0 | 7 |
| suffix / overlap | 200k | 0.22 ± 0.13 | 11 | 0 | 11 |
| suffix / overlap | 300k | 0.10 ± 0.10 | 5 | 0 | 5 |
| suffix / overlap | 400k | 0.12 ± 0.13 | 6 | 0 | 6 |
| suffix / overlap | 500k | 0.06 ± 0.09 | 3 | 0 | 3 |
| suffix / overlap | 600k | 0.04 ± 0.05 | 2 | 0 | 2 |

Total: **65 invalid walks; 0 localized; 65 unlocalized**.

Saved unlocalized reasons: `shared_codeword_ownership` = 65.

For shared-codeword ownership, the current graph-independent localizer declines to assign an arbitrary vertex sequence. This is limited diagnostic coverage, not proof that contextual localization is impossible. These samples remain included in invalid-walk rates, but not in the row-location tables.

## 5. Location of the first invalid edge

Scan the decoded vertex sequence left to right and record its first non-edge. `a→b` denotes source and destination **rows**, numbered 1–6, not vertex IDs. All **36 ordered row pairs**, including same-row transitions, are shown.

Denominator: localized cases within each seed. Average each seed’s conditional percentages; exclude seeds with zero localized cases. An all-`n/a` column has no localized cases. Sparse tables, especially under overlap, do not describe unlocalized errors.

| Condition | Training pairs | Eligible seeds | Localized cases |
|---|---|---|---|
| prefix / overlap | 200k | none | 0 |
| prefix / overlap | 300k | none | 0 |
| prefix / overlap | 400k | none | 0 |
| prefix / overlap | 500k | none | 0 |
| prefix / overlap | 600k | none | 0 |
| suffix / overlap | 200k | none | 0 |
| suffix / overlap | 300k | none | 0 |
| suffix / overlap | 400k | none | 0 |
| suffix / overlap | 500k | none | 0 |
| suffix / overlap | 600k | none | 0 |

### prefix / overlap

| Source row → destination row | 200k | 300k | 400k | 500k | 600k |
|---|---|---|---|---|---|
| 1→1 | n/a | n/a | n/a | n/a | n/a |
| 1→2 | n/a | n/a | n/a | n/a | n/a |
| 1→3 | n/a | n/a | n/a | n/a | n/a |
| 1→4 | n/a | n/a | n/a | n/a | n/a |
| 1→5 | n/a | n/a | n/a | n/a | n/a |
| 1→6 | n/a | n/a | n/a | n/a | n/a |
| 2→1 | n/a | n/a | n/a | n/a | n/a |
| 2→2 | n/a | n/a | n/a | n/a | n/a |
| 2→3 | n/a | n/a | n/a | n/a | n/a |
| 2→4 | n/a | n/a | n/a | n/a | n/a |
| 2→5 | n/a | n/a | n/a | n/a | n/a |
| 2→6 | n/a | n/a | n/a | n/a | n/a |
| 3→1 | n/a | n/a | n/a | n/a | n/a |
| 3→2 | n/a | n/a | n/a | n/a | n/a |
| 3→3 | n/a | n/a | n/a | n/a | n/a |
| 3→4 | n/a | n/a | n/a | n/a | n/a |
| 3→5 | n/a | n/a | n/a | n/a | n/a |
| 3→6 | n/a | n/a | n/a | n/a | n/a |
| 4→1 | n/a | n/a | n/a | n/a | n/a |
| 4→2 | n/a | n/a | n/a | n/a | n/a |
| 4→3 | n/a | n/a | n/a | n/a | n/a |
| 4→4 | n/a | n/a | n/a | n/a | n/a |
| 4→5 | n/a | n/a | n/a | n/a | n/a |
| 4→6 | n/a | n/a | n/a | n/a | n/a |
| 5→1 | n/a | n/a | n/a | n/a | n/a |
| 5→2 | n/a | n/a | n/a | n/a | n/a |
| 5→3 | n/a | n/a | n/a | n/a | n/a |
| 5→4 | n/a | n/a | n/a | n/a | n/a |
| 5→5 | n/a | n/a | n/a | n/a | n/a |
| 5→6 | n/a | n/a | n/a | n/a | n/a |
| 6→1 | n/a | n/a | n/a | n/a | n/a |
| 6→2 | n/a | n/a | n/a | n/a | n/a |
| 6→3 | n/a | n/a | n/a | n/a | n/a |
| 6→4 | n/a | n/a | n/a | n/a | n/a |
| 6→5 | n/a | n/a | n/a | n/a | n/a |
| 6→6 | n/a | n/a | n/a | n/a | n/a |

### suffix / overlap

| Source row → destination row | 200k | 300k | 400k | 500k | 600k |
|---|---|---|---|---|---|
| 1→1 | n/a | n/a | n/a | n/a | n/a |
| 1→2 | n/a | n/a | n/a | n/a | n/a |
| 1→3 | n/a | n/a | n/a | n/a | n/a |
| 1→4 | n/a | n/a | n/a | n/a | n/a |
| 1→5 | n/a | n/a | n/a | n/a | n/a |
| 1→6 | n/a | n/a | n/a | n/a | n/a |
| 2→1 | n/a | n/a | n/a | n/a | n/a |
| 2→2 | n/a | n/a | n/a | n/a | n/a |
| 2→3 | n/a | n/a | n/a | n/a | n/a |
| 2→4 | n/a | n/a | n/a | n/a | n/a |
| 2→5 | n/a | n/a | n/a | n/a | n/a |
| 2→6 | n/a | n/a | n/a | n/a | n/a |
| 3→1 | n/a | n/a | n/a | n/a | n/a |
| 3→2 | n/a | n/a | n/a | n/a | n/a |
| 3→3 | n/a | n/a | n/a | n/a | n/a |
| 3→4 | n/a | n/a | n/a | n/a | n/a |
| 3→5 | n/a | n/a | n/a | n/a | n/a |
| 3→6 | n/a | n/a | n/a | n/a | n/a |
| 4→1 | n/a | n/a | n/a | n/a | n/a |
| 4→2 | n/a | n/a | n/a | n/a | n/a |
| 4→3 | n/a | n/a | n/a | n/a | n/a |
| 4→4 | n/a | n/a | n/a | n/a | n/a |
| 4→5 | n/a | n/a | n/a | n/a | n/a |
| 4→6 | n/a | n/a | n/a | n/a | n/a |
| 5→1 | n/a | n/a | n/a | n/a | n/a |
| 5→2 | n/a | n/a | n/a | n/a | n/a |
| 5→3 | n/a | n/a | n/a | n/a | n/a |
| 5→4 | n/a | n/a | n/a | n/a | n/a |
| 5→5 | n/a | n/a | n/a | n/a | n/a |
| 5→6 | n/a | n/a | n/a | n/a | n/a |
| 6→1 | n/a | n/a | n/a | n/a | n/a |
| 6→2 | n/a | n/a | n/a | n/a | n/a |
| 6→3 | n/a | n/a | n/a | n/a | n/a |
| 6→4 | n/a | n/a | n/a | n/a | n/a |
| 6→5 | n/a | n/a | n/a | n/a | n/a |
| 6→6 | n/a | n/a | n/a | n/a | n/a |

## 6. Individual-seed results

### Semantic success

| Condition | Training pairs | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|---|---|---|
| prefix / overlap | 200k | 95.40 | 94.10 | 89.70 | 84.90 | 92.80 |
| prefix / overlap | 300k | 95.90 | 95.50 | 93.20 | 94.00 | 94.90 |
| prefix / overlap | 400k | 96.40 | 92.80 | 94.70 | 97.80 | 97.60 |
| prefix / overlap | 500k | 97.70 | 95.70 | 97.30 | 98.40 | 97.50 |
| prefix / overlap | 600k | 97.90 | 98.60 | 98.20 | 98.20 | 98.00 |
| suffix / overlap | 200k | 76.00 | 65.30 | 62.10 | 77.60 | 85.70 |
| suffix / overlap | 300k | 91.00 | 84.70 | 91.10 | 87.00 | 93.30 |
| suffix / overlap | 400k | 91.50 | 91.70 | 92.40 | 89.80 | 94.80 |
| suffix / overlap | 500k | 97.20 | 90.80 | 96.10 | 96.70 | 95.80 |
| suffix / overlap | 600k | 98.10 | 97.50 | 98.20 | 95.90 | 97.50 |

### Decodable

| Condition | Training pairs | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|---|---|---|
| prefix / overlap | 200k | 99.40 | 99.20 | 99.60 | 99.40 | 99.20 |
| prefix / overlap | 300k | 99.20 | 99.60 | 99.50 | 99.90 | 99.40 |
| prefix / overlap | 400k | 99.80 | 99.80 | 99.50 | 99.60 | 99.80 |
| prefix / overlap | 500k | 99.80 | 99.90 | 100.00 | 100.00 | 100.00 |
| prefix / overlap | 600k | 99.90 | 99.90 | 99.80 | 99.80 | 99.90 |
| suffix / overlap | 200k | 99.00 | 99.10 | 98.70 | 99.10 | 98.90 |
| suffix / overlap | 300k | 99.60 | 99.70 | 99.50 | 99.10 | 99.40 |
| suffix / overlap | 400k | 99.50 | 99.80 | 99.60 | 99.70 | 99.40 |
| suffix / overlap | 500k | 100.00 | 99.50 | 100.00 | 99.90 | 100.00 |
| suffix / overlap | 600k | 100.00 | 99.70 | 100.00 | 100.00 | 99.90 |

## Training-data sizes

These are saved actual budgets, not estimates. Each semantic sample count and pair count is identical across compared encodings/assignments/seeds at the indicated task and requested budget.

| Task | Requested training pairs | Actual training pairs | Training examples |
|---|---|---|---|
| iid | 200k | 200,001 | 64,995 |
| iid | 300k | 300,000 | 97,432 |
| iid | 400k | 400,003 | 129,813 |
| iid | 500k | 500,001 | 162,058 |
| iid | 600k | 600,002 | 194,200 |

## Sources

Collected read-only from `172.19.125.12:37195`, container `tuanha`, on 2026-11-24. No GPU jobs were changed. Source report SHA-256 checksums, model/data configs, codebooks, training summaries and full evaluation diagnostics are preserved in the snapshot.

- [Full source snapshot](E:/tuanha/programming/synthetic-language/recent_experiment_results_sources_20261124/iid_overlap_small.json)
- [Machine-readable aggregates](E:/tuanha/programming/synthetic-language/recent_experiment_results_sources_20261124/aggregated_results.json)
- [Collection manifest](E:/tuanha/programming/synthetic-language/recent_experiment_results_sources_20261124/collection_manifest.json)
