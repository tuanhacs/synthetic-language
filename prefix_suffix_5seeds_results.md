# Prefix and Suffix Path-QA Results — Five Training Seeds

## Experiment

- Task: cross-region path QA on a 6×6 grid; two overlapping training regions with two shared rows.
- Query length: 2–6 waypoints. Test queries start and end in opposite outer regions.
- Codeword assignment: disjoint. Repeated vertices are allowed within path segments.
- No CoT; no training or test noise.
- Model: base, `d_model=512`, `n_layers=10`, `n_heads=8`.
- Training: batch size 64; maximum 50,000 steps; LR reaches its minimum at step 20,000.
- Validation: every 500 steps, up to 100 batches; early-stopping patience 8 checks, minimum delta 0.0001 bits/token.
- Training seeds: 0, 1, 2, 3, 4. Data seed remains 0.
- Training sizes: 1.2M, 1.4M, 1.6M, 1.8M, 2.0M query-pair occurrences. These are not unique-pair counts; a query with L waypoints contributes L−1 occurrences.
- Evaluation: 1,000 samples per run, temperature 1.0.
- Coverage: all 50 evaluation reports were available. Within each code type/data size, the five seeds have the same dataset fingerprint.

Unless stated otherwise, entries are percentages expressed as **mean ± sample standard deviation across five training seeds (ddof=1)**. This is an unweighted average across seeds, not a pooled-sample calculation.

## 1. Overall test results

Denominator: all 1,000 evaluated samples in each run.

| Code type | Training pairs | Decodable | Valid walk | Semantic success |
|---|---:|---:|---:|---:|
| Prefix | 1.2M | 76.32 ± 6.09 | 73.68 ± 5.28 | 22.76 ± 8.29 |
| Prefix | 1.4M | 80.90 ± 8.61 | 78.54 ± 9.05 | 24.54 ± 8.06 |
| Prefix | 1.6M | 75.44 ± 10.24 | 74.10 ± 9.99 | 19.18 ± 4.54 |
| Prefix | 1.8M | 75.36 ± 4.29 | 72.78 ± 5.14 | 25.26 ± 8.43 |
| Prefix | 2.0M | 75.98 ± 10.08 | 73.12 ± 10.02 | 15.52 ± 2.83 |
| Suffix | 1.2M | 77.18 ± 5.71 | 72.08 ± 8.28 | 20.78 ± 13.94 |
| Suffix | 1.4M | 82.92 ± 6.15 | 79.26 ± 6.32 | 11.46 ± 5.14 |
| Suffix | 1.6M | 69.84 ± 16.56 | 65.72 ± 16.78 | 15.50 ± 6.13 |
| Suffix | 1.8M | 78.32 ± 13.94 | 73.70 ± 14.44 | 8.32 ± 2.65 |
| Suffix | 2.0M | 73.28 ± 12.75 | 69.02 ± 11.37 | 13.52 ± 4.61 |

## 2. Errors among valid walks

Denominator: valid-walk samples within each run. Intermediate-waypoint failure requires correct start/end vertices but failure to complete the waypoint sequence in the required order and with sufficient occurrences. Wrong-start and wrong-end errors can overlap; the columns are not an exclusive partition.

| Code type | Training pairs | Wrong start | Wrong end | Intermediate-waypoint failure, correct endpoints | Semantic success among valid walks |
|---|---:|---:|---:|---:|---:|
| Prefix | 1.2M | 0.11 ± 0.17 | 54.41 ± 16.35 | 14.11 ± 4.29 | 31.38 ± 12.37 |
| Prefix | 1.4M | 0.54 ± 0.63 | 51.95 ± 16.37 | 15.48 ± 4.10 | 32.07 ± 12.95 |
| Prefix | 1.6M | 0.35 ± 0.71 | 61.84 ± 8.89 | 11.68 ± 3.06 | 26.13 ± 6.54 |
| Prefix | 1.8M | 0.39 ± 0.44 | 45.65 ± 17.78 | 18.79 ± 6.71 | 35.17 ± 12.49 |
| Prefix | 2.0M | 0.78 ± 0.95 | 65.91 ± 6.62 | 11.71 ± 1.66 | 21.61 ± 5.50 |
| Suffix | 1.2M | 12.96 ± 4.46 | 41.39 ± 23.10 | 17.39 ± 8.67 | 28.40 ± 16.59 |
| Suffix | 1.4M | 13.12 ± 2.69 | 61.55 ± 11.77 | 10.49 ± 5.26 | 14.91 ± 7.80 |
| Suffix | 1.6M | 10.63 ± 4.08 | 49.87 ± 18.67 | 14.58 ± 5.06 | 25.01 ± 12.07 |
| Suffix | 1.8M | 12.40 ± 6.18 | 67.22 ± 16.22 | 8.46 ± 4.14 | 11.97 ± 6.03 |
| Suffix | 2.0M | 8.93 ± 2.42 | 58.50 ± 8.23 | 12.67 ± 3.61 | 19.95 ± 6.68 |

## 3. Decodable answers with invalid graph edges

Denominator: all evaluated samples. Every sample in this group had its first invalid edge localized; no unlocalized cases were reported.

| Training pairs | Prefix | Suffix |
|---|---:|---:|
| 1.2M | 2.64 ± 2.74 | 5.10 ± 2.72 |
| 1.4M | 2.36 ± 1.49 | 3.66 ± 1.05 |
| 1.6M | 1.34 ± 0.46 | 4.12 ± 0.47 |
| 1.8M | 2.58 ± 1.36 | 4.62 ± 2.34 |
| 2.0M | 2.86 ± 2.73 | 4.26 ± 2.15 |

## 4. Location of the first invalid edge

Each sample with an invalid walk contributes exactly one transition: the first non-edge encountered from left to right. `a → b` identifies source **row a** and destination **row b**, numbered 1–6, not vertex IDs. Same-row transitions are included.

Denominator: localized invalid-walk samples in each run. Entries below are mean ± sample standard deviation of these conditional percentages across seeds. The 36 mean percentages sum to 100% within rounding; standard deviations are not additive.

### Prefix

| Source row → destination row | 1.2M | 1.4M | 1.6M | 1.8M | 2.0M |
|---|---:|---:|---:|---:|---:|
| 1→1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 2.73 ± 2.77 | 0.00 ± 0.00 |
| 1→2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 3.94 ± 3.97 | 0.30 ± 0.67 |
| 1→3 | 3.43 ± 4.80 | 1.19 ± 1.75 | 0.00 ± 0.00 | 0.45 ± 1.02 | 0.30 ± 0.67 |
| 1→4 | 1.32 ± 2.28 | 1.62 ± 2.22 | 5.15 ± 5.33 | 1.74 ± 3.89 | 6.97 ± 8.88 |
| 1→5 | 9.11 ± 9.75 | 8.40 ± 13.05 | 7.09 ± 7.22 | 4.92 ± 9.48 | 2.99 ± 6.67 |
| 1→6 | 1.33 ± 2.98 | 1.19 ± 1.75 | 1.54 ± 3.44 | 0.57 ± 1.28 | 2.08 ± 4.66 |
| 2→1 | 3.70 ± 4.60 | 0.43 ± 0.95 | 5.54 ± 8.74 | 0.00 ± 0.00 | 2.00 ± 4.47 |
| 2→2 | 0.27 ± 0.60 | 0.91 ± 2.03 | 1.11 ± 2.48 | 0.00 ± 0.00 | 0.30 ± 0.67 |
| 2→3 | 4.96 ± 6.92 | 0.00 ± 0.00 | 0.00 ± 0.00 | 2.50 ± 5.59 | 0.00 ± 0.00 |
| 2→4 | 3.12 ± 6.27 | 0.43 ± 0.95 | 2.65 ± 3.71 | 2.12 ± 2.98 | 1.67 ± 3.73 |
| 2→5 | 11.83 ± 11.96 | 12.39 ± 13.03 | 10.85 ± 10.24 | 10.91 ± 9.93 | 7.44 ± 6.02 |
| 2→6 | 0.53 ± 1.19 | 1.82 ± 4.07 | 1.11 ± 2.48 | 4.51 ± 3.43 | 1.25 ± 2.80 |
| 3→1 | 0.27 ± 0.60 | 0.85 ± 1.90 | 2.00 ± 4.47 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3→2 | 0.27 ± 0.60 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3→3 | 0.00 ± 0.00 | 1.25 ± 2.80 | 2.00 ± 4.47 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3→4 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.30 ± 0.67 |
| 3→5 | 1.05 ± 2.35 | 0.43 ± 0.95 | 0.00 ± 0.00 | 0.00 ± 0.00 | 4.86 ± 4.66 |
| 3→6 | 0.53 ± 1.19 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 1.42 |
| 4→1 | 1.05 ± 2.35 | 2.50 ± 5.59 | 0.00 ± 0.00 | 1.82 ± 4.07 | 0.00 ± 0.00 |
| 4→2 | 1.96 ± 3.12 | 5.02 ± 5.87 | 3.11 ± 4.54 | 0.00 ± 0.00 | 0.30 ± 0.67 |
| 4→3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.30 ± 0.67 |
| 4→4 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.11 ± 2.48 | 0.00 ± 0.00 | 2.00 ± 4.47 |
| 4→5 | 0.27 ± 0.60 | 2.86 ± 6.39 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 4→6 | 2.00 ± 4.47 | 0.77 ± 1.72 | 0.00 ± 0.00 | 0.45 ± 1.02 | 0.00 ± 0.00 |
| 5→1 | 4.08 ± 3.85 | 4.49 ± 4.84 | 7.37 ± 4.95 | 2.65 ± 3.91 | 12.89 ± 16.34 |
| 5→2 | 14.24 ± 6.44 | 12.33 ± 11.77 | 18.39 ± 14.17 | 17.49 ± 11.04 | 17.45 ± 12.64 |
| 5→3 | 6.03 ± 6.36 | 6.98 ± 4.58 | 2.00 ± 4.47 | 3.53 ± 4.84 | 3.01 ± 4.12 |
| 5→4 | 3.12 ± 3.71 | 1.28 ± 2.85 | 5.76 ± 5.40 | 5.92 ± 7.98 | 3.93 ± 7.24 |
| 5→5 | 0.00 ± 0.00 | 0.00 ± 0.00 | 2.50 ± 5.59 | 0.87 ± 1.94 | 0.42 ± 0.93 |
| 5→6 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.54 ± 3.44 | 0.00 ± 0.00 | 0.42 ± 0.93 |
| 6→1 | 11.57 ± 6.76 | 9.01 ± 11.24 | 0.00 ± 0.00 | 6.61 ± 7.15 | 9.54 ± 8.76 |
| 6→2 | 6.98 ± 5.41 | 16.10 ± 15.95 | 6.94 ± 7.48 | 9.81 ± 5.83 | 8.69 ± 16.31 |
| 6→3 | 1.43 ± 3.19 | 1.54 ± 3.44 | 8.69 ± 6.05 | 2.84 ± 3.73 | 1.67 ± 3.73 |
| 6→4 | 5.01 ± 3.88 | 3.35 ± 2.39 | 3.54 ± 4.91 | 11.44 ± 12.58 | 5.24 ± 7.08 |
| 6→5 | 0.00 ± 0.00 | 1.19 ± 1.75 | 0.00 ± 0.00 | 2.17 ± 3.71 | 2.38 ± 3.45 |
| 6→6 | 0.53 ± 1.19 | 1.68 ± 2.72 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.30 ± 0.67 |

### Suffix

| Source row → destination row | 1.2M | 1.4M | 1.6M | 1.8M | 2.0M |
|---|---:|---:|---:|---:|---:|
| 1→1 | 0.84 ± 1.32 | 0.38 ± 0.86 | 1.97 ± 1.91 | 1.45 ± 1.46 | 1.48 ± 1.56 |
| 1→2 | 1.55 ± 1.13 | 1.25 ± 1.78 | 2.40 ± 2.68 | 0.58 ± 0.80 | 1.97 ± 2.19 |
| 1→3 | 0.85 ± 1.90 | 3.89 ± 4.27 | 2.02 ± 1.15 | 2.51 ± 2.39 | 1.13 ± 1.09 |
| 1→4 | 0.00 ± 0.00 | 1.06 ± 1.47 | 1.98 ± 1.14 | 0.53 ± 1.18 | 0.00 ± 0.00 |
| 1→5 | 9.52 ± 4.33 | 10.86 ± 4.86 | 6.32 ± 2.73 | 5.48 ± 5.55 | 9.09 ± 7.34 |
| 1→6 | 9.33 ± 5.13 | 4.39 ± 3.52 | 4.49 ± 5.65 | 4.42 ± 3.73 | 4.27 ± 2.27 |
| 2→1 | 1.66 ± 2.40 | 1.54 ± 3.44 | 0.57 ± 1.28 | 0.58 ± 0.80 | 2.05 ± 1.98 |
| 2→2 | 0.61 ± 1.36 | 0.00 ± 0.00 | 0.53 ± 1.18 | 0.32 ± 0.71 | 0.00 ± 0.00 |
| 2→3 | 0.23 ± 0.52 | 0.59 ± 1.32 | 0.44 ± 0.99 | 0.32 ± 0.71 | 0.00 ± 0.00 |
| 2→4 | 3.41 ± 3.12 | 0.97 ± 1.38 | 1.76 ± 2.41 | 2.06 ± 2.75 | 0.00 ± 0.00 |
| 2→5 | 9.46 ± 2.57 | 6.92 ± 6.44 | 12.97 ± 6.68 | 5.24 ± 4.37 | 10.90 ± 2.48 |
| 2→6 | 2.51 ± 3.12 | 4.47 ± 3.70 | 2.02 ± 2.34 | 3.23 ± 2.57 | 5.04 ± 4.42 |
| 3→1 | 0.94 ± 0.93 | 0.00 ± 0.00 | 1.84 ± 1.86 | 1.05 ± 2.35 | 1.07 ± 1.60 |
| 3→2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.05 ± 2.35 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3→3 | 0.57 ± 1.28 | 0.00 ± 0.00 | 0.43 ± 0.97 | 0.00 ± 0.00 | 0.49 ± 1.09 |
| 3→4 | 1.08 ± 1.84 | 0.77 ± 1.72 | 1.02 ± 1.41 | 0.32 ± 0.71 | 1.18 ± 2.63 |
| 3→5 | 0.43 ± 0.95 | 0.69 ± 1.54 | 1.94 ± 1.93 | 1.62 ± 2.27 | 0.71 ± 1.60 |
| 3→6 | 2.34 ± 4.61 | 0.00 ± 0.00 | 1.42 ± 2.04 | 1.57 ± 2.21 | 0.00 ± 0.00 |
| 4→1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.57 ± 1.28 | 0.47 ± 1.04 | 0.00 ± 0.00 |
| 4→2 | 2.00 ± 1.98 | 0.00 ± 0.00 | 0.57 ± 1.28 | 0.47 ± 1.04 | 0.71 ± 1.60 |
| 4→3 | 0.43 ± 0.95 | 0.00 ± 0.00 | 0.43 ± 0.97 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 4→4 | 0.00 ± 0.00 | 0.77 ± 1.72 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 4→5 | 1.57 ± 2.17 | 0.86 ± 1.19 | 1.44 ± 2.04 | 3.05 ± 3.51 | 3.56 ± 4.85 |
| 4→6 | 0.47 ± 1.04 | 0.77 ± 1.72 | 0.53 ± 1.18 | 0.67 ± 1.49 | 1.43 ± 3.19 |
| 5→1 | 10.97 ± 6.15 | 7.51 ± 4.51 | 9.89 ± 8.17 | 8.25 ± 7.79 | 10.76 ± 6.80 |
| 5→2 | 8.38 ± 8.23 | 7.40 ± 5.86 | 3.45 ± 3.83 | 8.88 ± 4.21 | 8.60 ± 6.37 |
| 5→3 | 3.32 ± 3.83 | 5.90 ± 4.05 | 4.42 ± 1.99 | 5.88 ± 6.02 | 6.14 ± 3.24 |
| 5→4 | 1.98 ± 1.97 | 2.71 ± 3.77 | 2.53 ± 2.92 | 1.59 ± 3.55 | 1.46 ± 2.55 |
| 5→5 | 0.89 ± 1.22 | 4.11 ± 4.08 | 2.54 ± 2.56 | 3.77 ± 4.00 | 4.96 ± 3.97 |
| 5→6 | 0.52 ± 0.72 | 1.07 ± 1.57 | 2.37 ± 1.60 | 1.72 ± 2.45 | 0.71 ± 1.60 |
| 6→1 | 5.82 ± 6.33 | 11.29 ± 6.47 | 8.74 ± 7.04 | 10.43 ± 6.54 | 5.70 ± 1.81 |
| 6→2 | 13.33 ± 7.55 | 13.79 ± 6.26 | 10.59 ± 7.84 | 16.29 ± 6.74 | 7.57 ± 8.38 |
| 6→3 | 1.32 ± 1.33 | 3.42 ± 2.88 | 0.91 ± 1.25 | 1.80 ± 2.79 | 2.66 ± 2.23 |
| 6→4 | 1.73 ± 2.59 | 1.07 ± 1.57 | 4.39 ± 2.68 | 1.19 ± 1.65 | 2.80 ± 4.30 |
| 6→5 | 1.94 ± 2.24 | 1.54 ± 3.44 | 1.46 ± 2.08 | 4.30 ± 5.41 | 3.56 ± 4.85 |
| 6→6 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## 5. Semantic success by individual seed

Denominator: all 1,000 evaluated samples in each run. Values are percentages, without averaging.

| Code type | Training pairs | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---:|---:|---:|---:|---:|---:|
| Prefix | 1.2M | 27.70 | 27.30 | 30.80 | 16.40 | 11.60 |
| Prefix | 1.4M | 18.20 | 35.90 | 20.10 | 18.30 | 30.20 |
| Prefix | 1.6M | 21.20 | 17.80 | 15.30 | 26.10 | 15.50 |
| Prefix | 1.8M | 21.30 | 31.00 | 32.90 | 28.70 | 12.40 |
| Prefix | 2.0M | 15.40 | 15.10 | 17.90 | 11.10 | 18.10 |
| Suffix | 1.2M | 8.20 | 13.20 | 22.70 | 43.90 | 15.90 |
| Suffix | 1.4M | 19.10 | 8.30 | 8.90 | 14.30 | 6.70 |
| Suffix | 1.6M | 15.50 | 24.10 | 9.80 | 9.60 | 18.50 |
| Suffix | 1.8M | 6.00 | 6.50 | 7.90 | 12.70 | 8.50 |
| Suffix | 2.0M | 8.60 | 10.00 | 18.80 | 17.90 | 12.30 |

## Source files

Collected from the existing evaluation reports in the server's `tuanha` container. Collection was read-only; no training or evaluation was rerun.

- [Complete report snapshot, provenance and aggregated metrics](C:/Users/footb/.codex/visualizations/2026/08/08/019fe186-9d3a-7692-8d16-93d6a21df189/prefix_suffix_5seeds_results.json)
- [Aggregated metrics, including row-pair counts and percentages](C:/Users/footb/.codex/visualizations/2026/08/08/019fe186-9d3a-7692-8d16-93d6a21df189/prefix_suffix_5seeds_summary.csv)
- [Individual results for all 50 runs](C:/Users/footb/.codex/visualizations/2026/08/08/019fe186-9d3a-7692-8d16-93d6a21df189/prefix_suffix_5seeds_per_run.csv)
