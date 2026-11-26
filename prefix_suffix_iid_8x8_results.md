# Prefix and Suffix IID Results — 8×8 Grid

## Experiment

- Graph: 8×8. Queries: 2–6 waypoints; segment length 2–14 vertices; repeats allowed. No CoT or noise.
- Task: IID. Prefix/suffix encodings; `power_x=6`; 1–4 codewords per vertex. Both disjoint and arbitrary-overlap assignments.
- Overlap: 12 shared codewords with support size 2–4 vertices, while queries use private codewords.
- Model: base; `d_model=512`, `n_layers=10`, `n_heads=8`. Batch size 64; AdamW; peak LR 0.0003; warmup 100 steps.
- Maximum 30,000 steps; cosine reaches minimum LR at step 20,000, then holds. Early stopping: patience 8 validation checks, minimum delta 0.0001 bits/token. Validation every 500 steps, up to 100 batches; checkpoint every 500 steps.
- Training seeds: 0. Data/encoding seeds: 0. Evaluation seed: 0; 1,000 samples per run, temperature 1.0, generation batch 512; best-validation checkpoints.
- Training budgets: 800k, 1M, 1.2M query-pair occurrences. An L-waypoint sample contributes L−1 pairs; these are not unique pair counts or numbers of examples.
- Shared latent pool and nested training subsets; fixed validation/test budgets of 100k query-pair occurrences each per task. Saved selection hashes match across compared encodings, assignments and training seeds at each budget.
- Verified 12/12 training and evaluation completion markers and complete saved error statistics. No evaluation was rerun.

Values are percentages for **seed 0 only**. No across-seed standard deviation can be estimated.

## 1. Overall test results

Denominator: all 1,000 evaluation samples per run.

| Condition | Training pairs | Decodable | Valid walk | Semantic success | Full success + EOS |
|---|---|---|---|---|---|
| prefix / disjoint | 800k | 99.70 | 99.60 | 96.00 | 96.00 |
| prefix / disjoint | 1M | 99.80 | 99.50 | 97.20 | 97.20 |
| prefix / disjoint | 1.2M | 100.00 | 99.90 | 98.80 | 98.80 |
| prefix / overlap | 800k | 100.00 | 100.00 | 98.70 | 98.70 |
| prefix / overlap | 1M | 99.80 | 99.80 | 98.60 | 98.60 |
| prefix / overlap | 1.2M | 99.80 | 99.80 | 99.00 | 99.00 |
| suffix / disjoint | 800k | 99.80 | 99.70 | 95.50 | 95.50 |
| suffix / disjoint | 1M | 99.90 | 99.90 | 96.90 | 96.90 |
| suffix / disjoint | 1.2M | 100.00 | 100.00 | 97.60 | 97.60 |
| suffix / overlap | 800k | 99.90 | 99.70 | 97.60 | 97.60 |
| suffix / overlap | 1M | 99.90 | 99.70 | 97.30 | 97.30 |
| suffix / overlap | 1.2M | 100.00 | 100.00 | 97.40 | 97.40 |

### Semantic-success comparison

| Training pairs | prefix / disjoint | prefix / overlap | suffix / disjoint | suffix / overlap |
|---|---|---|---|---|
| 800k | 96.00 | 98.70 | 95.50 | 97.60 |
| 1M | 97.20 | 98.60 | 96.90 | 97.30 |
| 1.2M | 98.80 | 99.00 | 97.60 | 97.40 |

## 2. Other overall checks

Denominator: all evaluated samples. Repeats are allowed, so simple-path compliance is not required for semantic success.

| Condition | Training pairs | Correct start | Correct end | Waypoints in order | Terminated with EOS |
|---|---|---|---|---|---|
| prefix / disjoint | 800k | 99.60 | 99.60 | 96.00 | 100.00 |
| prefix / disjoint | 1M | 99.50 | 99.50 | 97.20 | 100.00 |
| prefix / disjoint | 1.2M | 99.90 | 99.80 | 98.80 | 100.00 |
| prefix / overlap | 800k | 100.00 | 99.90 | 98.70 | 100.00 |
| prefix / overlap | 1M | 99.80 | 99.80 | 98.60 | 100.00 |
| prefix / overlap | 1.2M | 99.80 | 99.80 | 99.00 | 100.00 |
| suffix / disjoint | 800k | 99.50 | 99.70 | 95.50 | 100.00 |
| suffix / disjoint | 1M | 99.90 | 99.90 | 96.90 | 100.00 |
| suffix / disjoint | 1.2M | 100.00 | 99.60 | 97.60 | 100.00 |
| suffix / overlap | 800k | 99.70 | 99.70 | 97.60 | 100.00 |
| suffix / overlap | 1M | 99.70 | 99.70 | 97.30 | 100.00 |
| suffix / overlap | 1.2M | 100.00 | 100.00 | 97.40 | 100.00 |

## 3. Errors among valid walks

Denominator: valid-walk samples within each eligible seed. Wrong-start and wrong-end errors can overlap. Intermediate-waypoint failure requires correct endpoints but failure to satisfy the query waypoint sequence in order and with sufficient occurrences. Zero-denominator seeds are excluded.

| Condition | Training pairs | Eligible seeds | Wrong start | Wrong end | Intermediate-waypoint failure, correct endpoints | Semantic success among valid walks |
|---|---|---|---|---|---|---|
| prefix / disjoint | 800k | 0 | 0.00 | 0.00 | 3.61 | 96.39 |
| prefix / disjoint | 1M | 0 | 0.00 | 0.00 | 2.31 | 97.69 |
| prefix / disjoint | 1.2M | 0 | 0.00 | 0.10 | 1.00 | 98.90 |
| prefix / overlap | 800k | 0 | 0.00 | 0.10 | 1.20 | 98.70 |
| prefix / overlap | 1M | 0 | 0.00 | 0.00 | 1.20 | 98.80 |
| prefix / overlap | 1.2M | 0 | 0.00 | 0.00 | 0.80 | 99.20 |
| suffix / disjoint | 800k | 0 | 0.20 | 0.00 | 4.01 | 95.79 |
| suffix / disjoint | 1M | 0 | 0.00 | 0.00 | 3.00 | 97.00 |
| suffix / disjoint | 1.2M | 0 | 0.00 | 0.40 | 2.00 | 97.60 |
| suffix / overlap | 800k | 0 | 0.00 | 0.00 | 2.11 | 97.89 |
| suffix / overlap | 1M | 0 | 0.00 | 0.00 | 2.41 | 97.59 |
| suffix / overlap | 1.2M | 0 | 0.00 | 0.00 | 2.60 | 97.40 |

## 4. Decodable answers with invalid graph edges

Percentage denominator: all samples within each run. Counts below are pooled across the reported seeds; percentages are averaged across seeds.

| Condition | Training pairs | Invalid-walk percentage | Invalid walks | First edge localized | Unlocalized |
|---|---|---|---|---|---|
| prefix / disjoint | 800k | 0.10 | 1 | 1 | 0 |
| prefix / disjoint | 1M | 0.30 | 3 | 3 | 0 |
| prefix / disjoint | 1.2M | 0.10 | 1 | 1 | 0 |
| prefix / overlap | 800k | 0.00 | 0 | 0 | 0 |
| prefix / overlap | 1M | 0.00 | 0 | 0 | 0 |
| prefix / overlap | 1.2M | 0.00 | 0 | 0 | 0 |
| suffix / disjoint | 800k | 0.10 | 1 | 1 | 0 |
| suffix / disjoint | 1M | 0.00 | 0 | 0 | 0 |
| suffix / disjoint | 1.2M | 0.00 | 0 | 0 | 0 |
| suffix / overlap | 800k | 0.20 | 2 | 0 | 2 |
| suffix / overlap | 1M | 0.20 | 2 | 0 | 2 |
| suffix / overlap | 1.2M | 0.00 | 0 | 0 | 0 |

Total: **10 invalid walks; 6 localized; 4 unlocalized**.

Saved unlocalized reasons: `shared_codeword_ownership` = 4.

For shared-codeword ownership, the current graph-independent localizer declines to assign an arbitrary vertex sequence. This is limited diagnostic coverage, not proof that contextual localization is impossible. These samples remain included in invalid-walk rates, but not in the row-location tables.

## 5. Location of the first invalid edge

Scan the decoded vertex sequence left to right and record its first non-edge. `a→b` denotes source and destination **rows**, numbered 1–8, not vertex IDs. All **64 ordered row pairs**, including same-row transitions, are shown.

Denominator: localized cases within each seed. Average each seed’s conditional percentages; exclude seeds with zero localized cases. An all-`n/a` column has no localized cases. Sparse tables, especially under overlap, do not describe unlocalized errors.

| Condition | Training pairs | Eligible seeds | Localized cases |
|---|---|---|---|
| prefix / disjoint | 800k | 0 | 1 |
| prefix / disjoint | 1M | 0 | 3 |
| prefix / disjoint | 1.2M | 0 | 1 |
| prefix / overlap | 800k | none | 0 |
| prefix / overlap | 1M | none | 0 |
| prefix / overlap | 1.2M | none | 0 |
| suffix / disjoint | 800k | 0 | 1 |
| suffix / disjoint | 1M | none | 0 |
| suffix / disjoint | 1.2M | none | 0 |
| suffix / overlap | 800k | none | 0 |
| suffix / overlap | 1M | none | 0 |
| suffix / overlap | 1.2M | none | 0 |

### prefix / disjoint

| Source row → destination row | 800k | 1M | 1.2M |
|---|---|---|---|
| 1→1 | 0.00 | 0.00 | 0.00 |
| 1→2 | 0.00 | 0.00 | 0.00 |
| 1→3 | 0.00 | 0.00 | 0.00 |
| 1→4 | 0.00 | 0.00 | 0.00 |
| 1→5 | 0.00 | 0.00 | 0.00 |
| 1→6 | 0.00 | 0.00 | 0.00 |
| 1→7 | 0.00 | 0.00 | 0.00 |
| 1→8 | 0.00 | 0.00 | 0.00 |
| 2→1 | 0.00 | 0.00 | 0.00 |
| 2→2 | 0.00 | 0.00 | 0.00 |
| 2→3 | 0.00 | 0.00 | 0.00 |
| 2→4 | 0.00 | 0.00 | 0.00 |
| 2→5 | 0.00 | 0.00 | 0.00 |
| 2→6 | 0.00 | 0.00 | 0.00 |
| 2→7 | 0.00 | 0.00 | 0.00 |
| 2→8 | 0.00 | 0.00 | 0.00 |
| 3→1 | 0.00 | 0.00 | 0.00 |
| 3→2 | 0.00 | 0.00 | 0.00 |
| 3→3 | 0.00 | 0.00 | 0.00 |
| 3→4 | 0.00 | 0.00 | 0.00 |
| 3→5 | 0.00 | 0.00 | 0.00 |
| 3→6 | 0.00 | 0.00 | 0.00 |
| 3→7 | 0.00 | 0.00 | 0.00 |
| 3→8 | 0.00 | 0.00 | 0.00 |
| 4→1 | 0.00 | 0.00 | 0.00 |
| 4→2 | 0.00 | 0.00 | 0.00 |
| 4→3 | 0.00 | 0.00 | 0.00 |
| 4→4 | 0.00 | 0.00 | 0.00 |
| 4→5 | 0.00 | 33.33 | 0.00 |
| 4→6 | 0.00 | 0.00 | 0.00 |
| 4→7 | 0.00 | 0.00 | 0.00 |
| 4→8 | 0.00 | 0.00 | 0.00 |
| 5→1 | 0.00 | 0.00 | 0.00 |
| 5→2 | 0.00 | 0.00 | 0.00 |
| 5→3 | 0.00 | 0.00 | 0.00 |
| 5→4 | 0.00 | 0.00 | 0.00 |
| 5→5 | 0.00 | 0.00 | 0.00 |
| 5→6 | 0.00 | 0.00 | 0.00 |
| 5→7 | 0.00 | 0.00 | 0.00 |
| 5→8 | 0.00 | 0.00 | 0.00 |
| 6→1 | 0.00 | 0.00 | 100.00 |
| 6→2 | 0.00 | 0.00 | 0.00 |
| 6→3 | 0.00 | 0.00 | 0.00 |
| 6→4 | 0.00 | 0.00 | 0.00 |
| 6→5 | 0.00 | 33.33 | 0.00 |
| 6→6 | 0.00 | 0.00 | 0.00 |
| 6→7 | 0.00 | 0.00 | 0.00 |
| 6→8 | 0.00 | 0.00 | 0.00 |
| 7→1 | 0.00 | 0.00 | 0.00 |
| 7→2 | 0.00 | 0.00 | 0.00 |
| 7→3 | 0.00 | 0.00 | 0.00 |
| 7→4 | 0.00 | 0.00 | 0.00 |
| 7→5 | 0.00 | 0.00 | 0.00 |
| 7→6 | 0.00 | 33.33 | 0.00 |
| 7→7 | 0.00 | 0.00 | 0.00 |
| 7→8 | 0.00 | 0.00 | 0.00 |
| 8→1 | 100.00 | 0.00 | 0.00 |
| 8→2 | 0.00 | 0.00 | 0.00 |
| 8→3 | 0.00 | 0.00 | 0.00 |
| 8→4 | 0.00 | 0.00 | 0.00 |
| 8→5 | 0.00 | 0.00 | 0.00 |
| 8→6 | 0.00 | 0.00 | 0.00 |
| 8→7 | 0.00 | 0.00 | 0.00 |
| 8→8 | 0.00 | 0.00 | 0.00 |

### prefix / overlap

| Source row → destination row | 800k | 1M | 1.2M |
|---|---|---|---|
| 1→1 | n/a | n/a | n/a |
| 1→2 | n/a | n/a | n/a |
| 1→3 | n/a | n/a | n/a |
| 1→4 | n/a | n/a | n/a |
| 1→5 | n/a | n/a | n/a |
| 1→6 | n/a | n/a | n/a |
| 1→7 | n/a | n/a | n/a |
| 1→8 | n/a | n/a | n/a |
| 2→1 | n/a | n/a | n/a |
| 2→2 | n/a | n/a | n/a |
| 2→3 | n/a | n/a | n/a |
| 2→4 | n/a | n/a | n/a |
| 2→5 | n/a | n/a | n/a |
| 2→6 | n/a | n/a | n/a |
| 2→7 | n/a | n/a | n/a |
| 2→8 | n/a | n/a | n/a |
| 3→1 | n/a | n/a | n/a |
| 3→2 | n/a | n/a | n/a |
| 3→3 | n/a | n/a | n/a |
| 3→4 | n/a | n/a | n/a |
| 3→5 | n/a | n/a | n/a |
| 3→6 | n/a | n/a | n/a |
| 3→7 | n/a | n/a | n/a |
| 3→8 | n/a | n/a | n/a |
| 4→1 | n/a | n/a | n/a |
| 4→2 | n/a | n/a | n/a |
| 4→3 | n/a | n/a | n/a |
| 4→4 | n/a | n/a | n/a |
| 4→5 | n/a | n/a | n/a |
| 4→6 | n/a | n/a | n/a |
| 4→7 | n/a | n/a | n/a |
| 4→8 | n/a | n/a | n/a |
| 5→1 | n/a | n/a | n/a |
| 5→2 | n/a | n/a | n/a |
| 5→3 | n/a | n/a | n/a |
| 5→4 | n/a | n/a | n/a |
| 5→5 | n/a | n/a | n/a |
| 5→6 | n/a | n/a | n/a |
| 5→7 | n/a | n/a | n/a |
| 5→8 | n/a | n/a | n/a |
| 6→1 | n/a | n/a | n/a |
| 6→2 | n/a | n/a | n/a |
| 6→3 | n/a | n/a | n/a |
| 6→4 | n/a | n/a | n/a |
| 6→5 | n/a | n/a | n/a |
| 6→6 | n/a | n/a | n/a |
| 6→7 | n/a | n/a | n/a |
| 6→8 | n/a | n/a | n/a |
| 7→1 | n/a | n/a | n/a |
| 7→2 | n/a | n/a | n/a |
| 7→3 | n/a | n/a | n/a |
| 7→4 | n/a | n/a | n/a |
| 7→5 | n/a | n/a | n/a |
| 7→6 | n/a | n/a | n/a |
| 7→7 | n/a | n/a | n/a |
| 7→8 | n/a | n/a | n/a |
| 8→1 | n/a | n/a | n/a |
| 8→2 | n/a | n/a | n/a |
| 8→3 | n/a | n/a | n/a |
| 8→4 | n/a | n/a | n/a |
| 8→5 | n/a | n/a | n/a |
| 8→6 | n/a | n/a | n/a |
| 8→7 | n/a | n/a | n/a |
| 8→8 | n/a | n/a | n/a |

### suffix / disjoint

| Source row → destination row | 800k | 1M | 1.2M |
|---|---|---|---|
| 1→1 | 0.00 | n/a | n/a |
| 1→2 | 0.00 | n/a | n/a |
| 1→3 | 0.00 | n/a | n/a |
| 1→4 | 0.00 | n/a | n/a |
| 1→5 | 0.00 | n/a | n/a |
| 1→6 | 0.00 | n/a | n/a |
| 1→7 | 0.00 | n/a | n/a |
| 1→8 | 0.00 | n/a | n/a |
| 2→1 | 0.00 | n/a | n/a |
| 2→2 | 0.00 | n/a | n/a |
| 2→3 | 0.00 | n/a | n/a |
| 2→4 | 0.00 | n/a | n/a |
| 2→5 | 0.00 | n/a | n/a |
| 2→6 | 0.00 | n/a | n/a |
| 2→7 | 0.00 | n/a | n/a |
| 2→8 | 0.00 | n/a | n/a |
| 3→1 | 0.00 | n/a | n/a |
| 3→2 | 0.00 | n/a | n/a |
| 3→3 | 0.00 | n/a | n/a |
| 3→4 | 0.00 | n/a | n/a |
| 3→5 | 0.00 | n/a | n/a |
| 3→6 | 0.00 | n/a | n/a |
| 3→7 | 0.00 | n/a | n/a |
| 3→8 | 0.00 | n/a | n/a |
| 4→1 | 0.00 | n/a | n/a |
| 4→2 | 0.00 | n/a | n/a |
| 4→3 | 0.00 | n/a | n/a |
| 4→4 | 0.00 | n/a | n/a |
| 4→5 | 0.00 | n/a | n/a |
| 4→6 | 0.00 | n/a | n/a |
| 4→7 | 0.00 | n/a | n/a |
| 4→8 | 0.00 | n/a | n/a |
| 5→1 | 0.00 | n/a | n/a |
| 5→2 | 0.00 | n/a | n/a |
| 5→3 | 0.00 | n/a | n/a |
| 5→4 | 0.00 | n/a | n/a |
| 5→5 | 0.00 | n/a | n/a |
| 5→6 | 100.00 | n/a | n/a |
| 5→7 | 0.00 | n/a | n/a |
| 5→8 | 0.00 | n/a | n/a |
| 6→1 | 0.00 | n/a | n/a |
| 6→2 | 0.00 | n/a | n/a |
| 6→3 | 0.00 | n/a | n/a |
| 6→4 | 0.00 | n/a | n/a |
| 6→5 | 0.00 | n/a | n/a |
| 6→6 | 0.00 | n/a | n/a |
| 6→7 | 0.00 | n/a | n/a |
| 6→8 | 0.00 | n/a | n/a |
| 7→1 | 0.00 | n/a | n/a |
| 7→2 | 0.00 | n/a | n/a |
| 7→3 | 0.00 | n/a | n/a |
| 7→4 | 0.00 | n/a | n/a |
| 7→5 | 0.00 | n/a | n/a |
| 7→6 | 0.00 | n/a | n/a |
| 7→7 | 0.00 | n/a | n/a |
| 7→8 | 0.00 | n/a | n/a |
| 8→1 | 0.00 | n/a | n/a |
| 8→2 | 0.00 | n/a | n/a |
| 8→3 | 0.00 | n/a | n/a |
| 8→4 | 0.00 | n/a | n/a |
| 8→5 | 0.00 | n/a | n/a |
| 8→6 | 0.00 | n/a | n/a |
| 8→7 | 0.00 | n/a | n/a |
| 8→8 | 0.00 | n/a | n/a |

### suffix / overlap

| Source row → destination row | 800k | 1M | 1.2M |
|---|---|---|---|
| 1→1 | n/a | n/a | n/a |
| 1→2 | n/a | n/a | n/a |
| 1→3 | n/a | n/a | n/a |
| 1→4 | n/a | n/a | n/a |
| 1→5 | n/a | n/a | n/a |
| 1→6 | n/a | n/a | n/a |
| 1→7 | n/a | n/a | n/a |
| 1→8 | n/a | n/a | n/a |
| 2→1 | n/a | n/a | n/a |
| 2→2 | n/a | n/a | n/a |
| 2→3 | n/a | n/a | n/a |
| 2→4 | n/a | n/a | n/a |
| 2→5 | n/a | n/a | n/a |
| 2→6 | n/a | n/a | n/a |
| 2→7 | n/a | n/a | n/a |
| 2→8 | n/a | n/a | n/a |
| 3→1 | n/a | n/a | n/a |
| 3→2 | n/a | n/a | n/a |
| 3→3 | n/a | n/a | n/a |
| 3→4 | n/a | n/a | n/a |
| 3→5 | n/a | n/a | n/a |
| 3→6 | n/a | n/a | n/a |
| 3→7 | n/a | n/a | n/a |
| 3→8 | n/a | n/a | n/a |
| 4→1 | n/a | n/a | n/a |
| 4→2 | n/a | n/a | n/a |
| 4→3 | n/a | n/a | n/a |
| 4→4 | n/a | n/a | n/a |
| 4→5 | n/a | n/a | n/a |
| 4→6 | n/a | n/a | n/a |
| 4→7 | n/a | n/a | n/a |
| 4→8 | n/a | n/a | n/a |
| 5→1 | n/a | n/a | n/a |
| 5→2 | n/a | n/a | n/a |
| 5→3 | n/a | n/a | n/a |
| 5→4 | n/a | n/a | n/a |
| 5→5 | n/a | n/a | n/a |
| 5→6 | n/a | n/a | n/a |
| 5→7 | n/a | n/a | n/a |
| 5→8 | n/a | n/a | n/a |
| 6→1 | n/a | n/a | n/a |
| 6→2 | n/a | n/a | n/a |
| 6→3 | n/a | n/a | n/a |
| 6→4 | n/a | n/a | n/a |
| 6→5 | n/a | n/a | n/a |
| 6→6 | n/a | n/a | n/a |
| 6→7 | n/a | n/a | n/a |
| 6→8 | n/a | n/a | n/a |
| 7→1 | n/a | n/a | n/a |
| 7→2 | n/a | n/a | n/a |
| 7→3 | n/a | n/a | n/a |
| 7→4 | n/a | n/a | n/a |
| 7→5 | n/a | n/a | n/a |
| 7→6 | n/a | n/a | n/a |
| 7→7 | n/a | n/a | n/a |
| 7→8 | n/a | n/a | n/a |
| 8→1 | n/a | n/a | n/a |
| 8→2 | n/a | n/a | n/a |
| 8→3 | n/a | n/a | n/a |
| 8→4 | n/a | n/a | n/a |
| 8→5 | n/a | n/a | n/a |
| 8→6 | n/a | n/a | n/a |
| 8→7 | n/a | n/a | n/a |
| 8→8 | n/a | n/a | n/a |

## 6. Individual-seed results

### Semantic success

| Condition | Training pairs | Seed 0 |
|---|---|---|
| prefix / disjoint | 800k | 96.00 |
| prefix / disjoint | 1M | 97.20 |
| prefix / disjoint | 1.2M | 98.80 |
| prefix / overlap | 800k | 98.70 |
| prefix / overlap | 1M | 98.60 |
| prefix / overlap | 1.2M | 99.00 |
| suffix / disjoint | 800k | 95.50 |
| suffix / disjoint | 1M | 96.90 |
| suffix / disjoint | 1.2M | 97.60 |
| suffix / overlap | 800k | 97.60 |
| suffix / overlap | 1M | 97.30 |
| suffix / overlap | 1.2M | 97.40 |

### Decodable

| Condition | Training pairs | Seed 0 |
|---|---|---|
| prefix / disjoint | 800k | 99.70 |
| prefix / disjoint | 1M | 99.80 |
| prefix / disjoint | 1.2M | 100.00 |
| prefix / overlap | 800k | 100.00 |
| prefix / overlap | 1M | 99.80 |
| prefix / overlap | 1.2M | 99.80 |
| suffix / disjoint | 800k | 99.80 |
| suffix / disjoint | 1M | 99.90 |
| suffix / disjoint | 1.2M | 100.00 |
| suffix / overlap | 800k | 99.90 |
| suffix / overlap | 1M | 99.90 |
| suffix / overlap | 1.2M | 100.00 |

## Training-data sizes

These are saved actual budgets, not estimates. Each semantic sample count and pair count is identical across compared encodings/assignments/seeds at the indicated task and requested budget.

| Task | Requested training pairs | Actual training pairs | Training examples |
|---|---|---|---|
| iid | 800k | 800,000 | 268,151 |
| iid | 1M | 1,000,001 | 334,800 |
| iid | 1.2M | 1,200,001 | 401,627 |

## Sources

Collected read-only from `172.19.125.12:37195`, container `tuanha`, on 2026-11-24. No GPU jobs were changed. Source report SHA-256 checksums, model/data configs, codebooks, training summaries and full evaluation diagnostics are preserved in the snapshot.

- [Full source snapshot](E:/tuanha/programming/synthetic-language/recent_experiment_results_sources_20261124/iid_8x8.json)
- [Machine-readable aggregates](E:/tuanha/programming/synthetic-language/recent_experiment_results_sources_20261124/aggregated_results.json)
- [Collection manifest](E:/tuanha/programming/synthetic-language/recent_experiment_results_sources_20261124/collection_manifest.json)
