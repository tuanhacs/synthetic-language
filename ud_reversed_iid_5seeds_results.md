# Reversed UD Path-QA Results — IID, Five Seeds

## Experiment

- Graph: 6×6. Queries: 2–6 waypoints; segment length 2–14 vertices; repeats allowed. No CoT or noise.
- Encoding: UD; each codeword in `hard_ud_codebook_200.json` reversed individually, preserving word-array order. No query, waypoint or path reversal. Assignment: disjoint; 1–4 codewords per vertex.
- Task: IID; train, validation and test use the same sampling distribution. Each model is trained independently, not fine-tuned from a cross-region checkpoint.
- Model: base; `d_model=512`, `n_layers=10`, `n_heads=8`. Batch size 48; AdamW; peak LR 0.0003; warmup 100 steps.
- Maximum 50,000 steps
- Training seeds: 0, 1, 2, 3, 4. Data/encoding seeds: 0. Evaluation seed: 0; 1,000 samples per run, temperature 1.0, generation batch 512; best-validation checkpoints.
- Training budgets: 1.6M, 1.8M, 2M, 2.2M, 2.4M query-pair occurrences. An L-waypoint sample contributes L−1 pairs; these are not unique pair counts or numbers of examples.
- Shared latent pool and nested training subsets; fixed validation/test budgets of 100k query-pair occurrences each per task. Saved selection hashes match across training seeds at each budget.
- Verified 25/25 training and evaluation completion markers and complete saved error statistics. No evaluation was rerun.

Values are percentages expressed as **mean ± sample standard deviation across training seeds (ddof=1)**. Conditional percentages are calculated within each seed, then averaged unweighted over eligible seeds. A singleton has no estimated SD; `n/a` means no defined observations, not zero.

## 1. Overall test results

Denominator: all 1,000 evaluation samples per run.

| Training pairs | Decodable | Valid walk | Semantic success | Full success + EOS |
|---|---|---|---|---|
| 1.6M | 99.94 ± 0.05 | 99.94 ± 0.05 | 96.72 ± 3.72 | 96.72 ± 3.72 |
| 1.8M | 99.94 ± 0.09 | 99.94 ± 0.09 | 98.96 ± 0.71 | 98.96 ± 0.71 |
| 2M | 99.96 ± 0.05 | 99.96 ± 0.05 | 98.68 ± 0.65 | 98.68 ± 0.65 |
| 2.2M | 99.96 ± 0.05 | 99.96 ± 0.05 | 99.18 ± 0.45 | 99.18 ± 0.45 |
| 2.4M | 99.94 ± 0.09 | 99.94 ± 0.09 | 98.82 ± 0.65 | 98.82 ± 0.65 |

## 2. Other overall checks

Denominator: all evaluated samples. Repeats are allowed, so simple-path compliance is not required for semantic success.

| Training pairs | Correct start | Correct end | Waypoints in order | Terminated with EOS |
|---|---|---|---|---|
| 1.6M | 99.92 ± 0.08 | 99.92 ± 0.04 | 96.72 ± 3.72 | 99.98 ± 0.04 |
| 1.8M | 99.92 ± 0.08 | 99.92 ± 0.08 | 98.96 ± 0.71 | 100.00 ± 0.00 |
| 2M | 99.88 ± 0.04 | 99.92 ± 0.08 | 98.68 ± 0.65 | 99.98 ± 0.04 |
| 2.2M | 99.92 ± 0.04 | 99.94 ± 0.05 | 99.18 ± 0.45 | 99.98 ± 0.04 |
| 2.4M | 99.92 ± 0.11 | 99.92 ± 0.13 | 98.82 ± 0.65 | 100.00 ± 0.00 |

## 3. Errors among valid walks

Denominator: valid-walk samples within each eligible seed. Wrong-start and wrong-end errors can overlap. Intermediate-waypoint failure requires correct endpoints but failure to satisfy the query waypoint sequence in order and with sufficient occurrences. Zero-denominator seeds are excluded.

| Training pairs | Eligible seeds | Wrong start | Wrong end | Intermediate-waypoint failure, correct endpoints | Semantic success among valid walks |
|---|---|---|---|---|---|
| 1.6M | 0, 1, 2, 3, 4 | 0.02 ± 0.04 | 0.02 ± 0.04 | 3.18 ± 3.72 | 96.78 ± 3.75 |
| 1.8M | 0, 1, 2, 3, 4 | 0.02 ± 0.04 | 0.02 ± 0.04 | 0.94 ± 0.76 | 99.02 ± 0.74 |
| 2M | 0, 1, 2, 3, 4 | 0.08 ± 0.04 | 0.04 ± 0.05 | 1.16 ± 0.60 | 98.72 ± 0.63 |
| 2.2M | 0, 1, 2, 3, 4 | 0.04 ± 0.05 | 0.02 ± 0.04 | 0.72 ± 0.46 | 99.22 ± 0.50 |
| 2.4M | 0, 1, 2, 3, 4 | 0.02 ± 0.04 | 0.02 ± 0.04 | 1.08 ± 0.68 | 98.88 ± 0.68 |

## 4. Decodable answers with invalid graph edges

Percentage denominator: all samples within each run. Counts below are pooled across the reported seeds; percentages are averaged across seeds.

| Training pairs | Invalid-walk percentage | Invalid walks | First edge localized | Unlocalized |
|---|---|---|---|---|
| 1.6M | 0.00 ± 0.00 | 0 | 0 | 0 |
| 1.8M | 0.00 ± 0.00 | 0 | 0 | 0 |
| 2M | 0.00 ± 0.00 | 0 | 0 | 0 |
| 2.2M | 0.00 ± 0.00 | 0 | 0 | 0 |
| 2.4M | 0.00 ± 0.00 | 0 | 0 | 0 |

Total: **0 invalid walks; 0 localized; 0 unlocalized**.

## 5. Location of the first invalid edge

Scan the decoded vertex sequence left to right and record its first non-edge. `a→b` denotes source and destination **rows**, numbered 1–6, not vertex IDs. All **36 ordered row pairs**, including same-row transitions, are shown.

Denominator: localized cases within each seed. Average each seed’s conditional percentages; exclude seeds with zero localized cases. An all-`n/a` column has no localized cases. Sparse tables, especially under overlap, do not describe unlocalized errors.

| Training pairs | Eligible seeds | Localized cases |
|---|---|---|
| 1.6M | none | 0 |
| 1.8M | none | 0 |
| 2M | none | 0 |
| 2.2M | none | 0 |
| 2.4M | none | 0 |

| Source row → destination row | 1.6M | 1.8M | 2M | 2.2M | 2.4M |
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

| Training pairs | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|---|---|
| 1.6M | 98.00 | 98.40 | 98.20 | 98.90 | 90.10 |
| 1.8M | 99.30 | 99.30 | 97.70 | 99.30 | 99.20 |
| 2M | 97.90 | 98.50 | 99.60 | 99.00 | 98.40 |
| 2.2M | 99.40 | 98.60 | 99.00 | 99.80 | 99.10 |
| 2.4M | 98.90 | 98.80 | 99.60 | 99.00 | 97.80 |

### Decodable

| Training pairs | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|---|---|
| 1.6M | 100.00 | 99.90 | 99.90 | 99.90 | 100.00 |
| 1.8M | 99.90 | 100.00 | 100.00 | 100.00 | 99.80 |
| 2M | 100.00 | 99.90 | 100.00 | 100.00 | 99.90 |
| 2.2M | 99.90 | 100.00 | 100.00 | 99.90 | 100.00 |
| 2.4M | 100.00 | 100.00 | 99.80 | 100.00 | 99.90 |

## Training-data sizes

These are saved actual budgets, not estimates. Each semantic sample count and pair count is identical across training seeds at the indicated task and requested budget.

| Requested training pairs | Actual training pairs | Training examples |
|---|---|---|
| 1.6M | 1,600,001 | 515,131 |
| 1.8M | 1,800,003 | 578,973 |
| 2M | 2,000,000 | 642,669 |
| 2.2M | 2,200,001 | 706,351 |
| 2.4M | 2,400,000 | 770,254 |

## Sources

Collected read-only from `172.19.125.12:37195`, container `tuanha`, on 2026-11-24. No GPU jobs were changed. Source report SHA-256 checksums, model/data configs, codebooks, training summaries and full evaluation diagnostics are preserved in the snapshot.

- [Full source snapshot](E:/tuanha/programming/synthetic-language/recent_experiment_results_sources_20261124/ud_reversed.json)
- [Machine-readable aggregates](E:/tuanha/programming/synthetic-language/recent_experiment_results_sources_20261124/aggregated_results.json)
- [Collection manifest](E:/tuanha/programming/synthetic-language/recent_experiment_results_sources_20261124/collection_manifest.json)
