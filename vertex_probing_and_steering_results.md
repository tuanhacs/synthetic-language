# Vertex representations and final-layer steering in synthetic path question answering

## Overview

This study examines vertex information in a frozen transformer trained on synthetic path question answering. Linear probes identify the current vertex and the model's preferred next vertex from representations recorded after each transformer layer. A subsequent intervention uses the final-layer next-vertex probe to steer the model toward a different continuation.

Current-vertex classification generalizes across codeword forms with 99.84% held-out-form accuracy at layer 5 and 100% at layers 6–8. Next-vertex classification reaches 82.02% test accuracy at layer 8. Steering is evaluated on 25 cases in each direction. At a perturbation magnitude equal to half the original representation norm, the preferred next bit changes in 88% of 0 → 1 cases and 92% of 1 → 0 cases. The target vertex becomes the most probable continuation in 76% of cases in both directions.

## 1. Experimental setting

The task is defined on a 6×6 grid. Each vertex has one or more binary codewords, and a query specifies an ordered sequence of waypoint vertices. The model generates an encoded graph walk that starts at the first waypoint, visits the remaining waypoints in order, and ends at the last waypoint. Repeated vertices are permitted.

A complete sequence has the following format:

~~~text
BOS encoded_query _ encoded_answer EOS
~~~

Codewords are concatenated without separators within the query and answer. Prefix-free encoding provides unambiguous codeword boundaries, while disjoint assignment ensures that each codeword belongs to exactly one vertex.

| Setting | Value |
|---|---|
| Graph | 6×6 grid, 36 vertices |
| Encoding | Prefix-free, disjoint |
| Codebook | 75 codewords; 1–4 per vertex; lengths 6–10 bits |
| Query length | 2–6 waypoints |
| Data split | IID |
| Path policy | Repeated vertices allowed |
| Chain of thought | None |
| Requested language-model training budget | 600,000 adjacent query-pair occurrences |
| Model | 384-dimensional representations, 8 layers, 6 attention heads |
| Training and analysis seed | 0 |

The training budget counts consecutive waypoint-pair occurrences, including repetitions across examples. It is not a count of distinct pairs or QA examples.

The language model remains frozen throughout all analyses. The current-vertex experiment uses one fitting codeword per vertex. The next-vertex classifier is trained separately and provides the directions used in the steering experiment.

## 2. Representation extraction and probe training

### 2.1 Analysis examples

Analysis prefixes are drawn from the first 20,000 examples in the original QA test split. Each reference answer contributes candidate prefixes ending at complete codeword boundaries. For example, an answer beginning with the walk 0 → 6 → 7 supplies a prefix ending at vertex 7:

~~~text
encoded_query _ codeword(0) codeword(6) codeword(7)
~~~

The spaces are illustrative. For each prefix, the representation at the last bit is extracted after every complete transformer block. Each observation therefore contains eight 384-dimensional vectors, one per layer. The final-layer vector is recorded before the model's final normalization and output head.

These are reference-answer prefixes rather than model-generated histories. Future answer tokens are excluded from representation extraction.

### 2.2 Analysis partitions

The reported fitting and test examples come from separate groups within the original QA test split. A deterministic hash of each ordered semantic query determines its group. All encoded variants and answer prefixes associated with the same ordered query remain in the same group, preventing the same query from appearing in both fitting and test data.

Within each group, a bounded random sample retains prefixes for each current vertex. The resulting sample counts depend on these caps and subsequent filtering.

### 2.3 Linear classifiers

A separate 36-class linear classifier is fitted at each layer:

\[
P_{\mathrm{probe}}(v\mid h_\ell)
=
\operatorname{softmax}(W_\ell h_\ell+b_\ell)_v,
\]

where \(h_\ell\) is the recorded representation after layer \(\ell\) and \(v\) is a vertex label. Prediction selects the class with the highest score.

Each classifier is trained on the fitting examples by adjusting its weights to assign higher probability to the correct vertex labels. The language model itself remains unchanged. After training, test examples are used to measure classification accuracy without updating the classifier.

The two probing experiments differ in their labels and codeword restrictions, as described below.

## 3. Current-vertex identification across codeword forms

### 3.1 Method

The current-vertex label is the known endpoint of the reference-answer prefix. The experiment tests whether a classifier fitted on one codeword form can recognize the same vertex through its other forms.

For each vertex, only the first listed codeword is permitted at the classified endpoint in fitting examples. The remaining codewords are excluded from those endpoints and evaluated in the held-out-form test subset.

Vertex 4 provides a concrete example:

| Codeword for vertex 4 | Endpoint use |
|---|---|
| 001000101 | Fitting |
| 0011101 | Held-out-form testing |
| 0001010101 | Held-out-form testing |

All three forms have label 4. Successful classification of the latter two forms indicates transfer beyond the endpoint encoding used to fit the probe.

This restriction applies to the final codeword being classified. Other forms may occur earlier in fitting prefixes, and all forms were available during language-model training.

| Partition or subset | Prefixes | Sampling |
|---|---:|---|
| Fitting | 7,200 | 200 per current vertex |
| Main test | 3,600 | 100 per current vertex |
| Held-out-form test subset | 1,284 | Subset of the main test |

The held-out-form subset covers the 21 vertices with multiple codewords. Main-test sampling does not restrict endpoint forms.

### 3.2 Results

All accuracies are percentages.

| Layer | Fit accuracy | Main test accuracy | Held-out-form accuracy |
|---|---:|---:|---:|
| 1 | 87.24 | 56.89 | 4.44 |
| 2 | 100.00 | 69.86 | 15.58 |
| 3 | 100.00 | 75.75 | 32.01 |
| 4 | 100.00 | 93.86 | 82.79 |
| 5 | 100.00 | 99.94 | 99.84 |
| 6 | 100.00 | 100.00 | 100.00 |
| 7 | 100.00 | 100.00 | 100.00 |
| 8 | 100.00 | 100.00 | 100.00 |

Early-layer classification depends strongly on the fitting form: layer 2 achieves perfect fitting accuracy but only 15.58% held-out-form accuracy. Cross-form performance rises to 82.79% at layer 4 and 99.84% at layer 5, with only two errors among 1,284 held-out-form observations. Layers 6–8 classify all selected held-out forms correctly.

These results support increasingly codeword-general, linearly accessible current-vertex information in later layers.

## 4. Model-preferred next-vertex identification

### 4.1 Behavioral labels

Next-vertex labels are obtained from the frozen model's continuation probabilities. They identify the model's preferred next vertex, rather than the next vertex chosen in the reference answer.

For an observed query-and-answer prefix \(H\) and candidate codeword \(w=w_1\ldots w_m\), the model assigns probability:

\[
P(w\mid H)
=
\prod_{j=1}^{m}P(w_j\mid H,w_{<j}).
\]

Candidate codewords are scored autoregressively with their preceding bits supplied at each step. The probability mass for vertex \(v\) is the sum over its assigned codewords:

\[
M_v(H)=\sum_{w\in C(v)}P(w\mid H),
\qquad
y(H)=\arg\max_v M_v(H).
\]

All 75 assigned codewords contribute. A vertex with several moderately probable codewords can therefore be preferred over a vertex with one individually more probable codeword. Prefix-free, disjoint codebooks make the candidate codeword events non-overlapping.

The label \(y(H)\) is computed from these scores. The probe input is extracted separately from \(H\) alone, without candidate future bits. Recognized-codeword mass can be below one because the model may stop or produce an unrecognized continuation.

### 4.2 Analysis sample

The fitting and test caps are 100 and 25 prefixes per current vertex, respectively. Prefixes whose current vertex already equals the query's final destination are removed to focus on continuation.

| Partition | Cap per current vertex | Retained prefixes |
|---|---:|---:|
| Fitting | 100 | 3,383 |
| Test | 25 | 851 |

All 36 next-vertex classes are represented. Sampling is organized by current vertex, so the resulting next-vertex labels are not equally frequent. A predictor that always selects the most frequent fitting label obtains 3.17% test accuracy.

This experiment has no held-out-codeword-form restriction. Evaluation measures generalization across the semantic-query partitions.

### 4.3 Results

All accuracies are percentages.

| Layer | Fit accuracy | Test accuracy |
|---|---:|---:|
| 1 | 28.61 | 23.74 |
| 2 | 66.69 | 37.72 |
| 3 | 92.96 | 35.96 |
| 4 | 98.37 | 35.72 |
| 5 | 97.64 | 37.96 |
| 6 | 100.00 | 52.17 |
| 7 | 100.00 | 61.10 |
| 8 | 99.76 | 82.02 |

Next-vertex preference becomes more accessible in later layers. Test accuracy increases from 37.96% at layer 5 to 52.17%, 61.10%, and 82.02% at layers 6, 7, and 8, respectively. The final-layer result measures agreement with the model's highest-probability vertex on 851 held-out-query prefixes.

The substantial fitting–test gaps in intermediate layers indicate that fitting accuracy alone overstates generalization. Current-vertex and next-vertex accuracies are also not directly comparable because the experiments use different labels, sample sizes, and codeword restrictions.

## 5. Final-layer intervention

### 5.1 Case selection

The steering experiment uses the final-layer next-vertex classifier described in Section 4 and 50 distinct test queries, divided equally between two directions:

| Direction | Original preferred next vertex | Target vertex | Cases |
|---|---|---|---:|
| 0 → 1 | All codewords start with 0 | All codewords start with 1 | 25 |
| 1 → 0 | All codewords start with 1 | All codewords start with 0 | 25 |

The model's unmodified top next token must agree with the original vertex's first bit. Vertices with codewords starting with both bits are excluded from this selection.

Both source and target vertices must be legal neighbors of the current vertex. The target must also occur as a model-preferred next-vertex label in fitting examples with the same current vertex. This defines a selected set of locally valid alternative continuations.

### 5.2 Steering direction and controls

Let \(a\) denote the original preferred vertex and \(b\) the target. Their final-layer classifier weight contrast defines a unit direction:

\[
u_{a\rightarrow b}
=
\frac{W_b-W_a}{\|W_b-W_a\|}.
\]

The final-block representation at the last prefix position is modified as:

\[
h'=h+\Delta h,
\qquad
\Delta h=\alpha\|h\|u_{a\rightarrow b}.
\]

The contrast increases the classifier's target-versus-source score difference. Its effect on the language model is measured after passing \(h'\) through the normal final normalization and output head. The intervention changes one representation at one position; model weights and input tokens remain fixed.

Strength \(\alpha\) specifies the added vector's norm relative to the original representation norm. The probe direction and both controls below are applied with the same added-vector length, \(\alpha\|h\|\), for each case.

**Random-direction control.** Three random unit directions are sampled for each case and their outcomes are averaged. This measures how often an equally large but untargeted change produces the desired output. A probe direction that performs better than this control provides evidence that its orientation matters.

**Direct output-bit control.** This direction is constructed from the language model's output layer, without using vertex-probe weights. The output layer has one weight vector for token 0 and another for token 1; these weights determine how the final representation contributes to each token's score. Their difference provides a direction intended to favor one bit over the other.

Let \(r_0\) and \(r_1\) be those output weight vectors, and let \(\gamma\) be the model's learned coordinate-wise scaling vector in its final normalization. The control directions are:

\[
d_{0\rightarrow1}
=\frac{\gamma\odot(r_1-r_0)}{\|\gamma\odot(r_1-r_0)\|},
\qquad
d_{1\rightarrow0}=-d_{0\rightarrow1},
\]

where \(\odot\) denotes element-by-element multiplication. The scaling vector is included because the intervention is applied before final normalization. All of these parameters belong to the frozen language model.

This control tests whether vertex-probe steering provides an advantage over directly favoring the required output bit. If direct bit steering performs as well as probe steering, changing first-bit preference remains an alternative explanation for the observed vertex changes.

The comparison is summarized below:

| Intervention | Information used | Role |
|---|---|---|
| Probe direction | Target and source vertex-classifier weights | Main intervention |
| Random direction | No vertex or output-bit information | Untargeted control |
| Direct output-bit direction | Language-model output weights for the two bits | Targeted bit-control benchmark |

### 5.3 Outcome measures

| Metric | Definition |
|---|---|
| Mean target-bit probability | Mean probability of 1 for 0 → 1 cases, or 0 for 1 → 0 cases |
| Mean target-vertex probability | Mean probability mass summed over the target vertex's codewords |
| Bit-flip rate | Fraction of cases in which the target bit becomes the highest-probability next token |
| Target-vertex mode rate | Fraction in which the target becomes the highest-mass next vertex |

These outcomes are calculated from the language model's output probabilities, not the probe's classification of the modified representation.

The patch is applied after the final transformer block, so it directly changes only the next-token distribution. Under teacher-forced candidate scoring, subsequent candidate-bit probabilities remain unchanged. Complete codeword probabilities can therefore be updated by replacing their first-bit factor:

\[
P_{\mathrm{patched}}(w\mid H)
=
P_{\mathrm{original}}(w\mid H)
\frac{P_{\mathrm{patched}}(w_1\mid H)}
{P_{\mathrm{original}}(w_1\mid H)}.
\]

### 5.4 Recorded intervention examples

#### 0 → 1: preferred vertex 11 changes to vertex 16

A selected query specifies waypoints 33 → 16 → 11 → 17 → 12 → 14. Its reference-answer prefix ends with:

~~~text
... → 4 → 5 → 11 → 10 → 11 → 17
~~~

The full preceding history is included in the model input. At this boundary, the current vertex is 17 and the preferred next vertex is 11. Vertex 11 has codewords 00010011 and 000001101, both beginning with 0. The target, vertex 16, has codeword 100000001, beginning with 1. Both vertices are neighbors of 17.

Applying the normalized classifier contrast for vertex 16 versus vertex 11 at \(\alpha=0.5\) produces:

| Measurement | Original | Patched |
|---|---:|---:|
| P(next bit = 1) | 29.09% | 82.94% |
| Probability mass of vertex 16 | 29.09% | 82.94% |
| Preferred next bit | 0 | 1 |
| Preferred next vertex | 11 | 16 |

The intervention changes both the next-bit decision and the preferred next vertex in this example.

#### 1 → 0: preferred vertex 2 changes to vertex 4

Another selected query specifies waypoints 29 → 12 → 11 → 2 → 4. Its reference-answer prefix ends with:

~~~text
... → 17 → 11 → 5 → 4 → 3 → 4 → 3
~~~

The current vertex is 3. The original preferred next vertex is 2, whose codeword 111100 starts with 1. The target is vertex 4, whose three codewords all start with 0. Both are legal neighbors of vertex 3.

Applying the normalized classifier contrast for vertex 4 versus vertex 2 at \(\alpha=0.5\) produces:

| Measurement | Original | Patched |
|---|---:|---:|
| P(next bit = 0) | 10.60% | 58.27% |
| Probability mass of vertex 4 | 10.60% | 58.27% |
| Preferred next bit | 1 | 0 |
| Preferred next vertex | 2 | 4 |

### 5.5 Aggregate results

All probability and rate columns are percentages. Each direction has its own set of 25 selected queries; counts and averages are calculated separately within each set.

#### 0 → 1 steering

| Strength \(\alpha\) | Mean P(1) | Mean target-vertex probability | Bit-flip rate | Target-vertex mode rate |
|---|---:|---:|---:|---:|
| 0.00 | 27.27 | 22.23 | 0% (0/25) | 0% (0/25) |
| 0.05 | 31.56 | 25.78 | 16% (4/25) | 12% (3/25) |
| 0.10 | 36.15 | 29.57 | 32% (8/25) | 48% (12/25) |
| 0.25 | 50.49 | 41.54 | 60% (15/25) | 56% (14/25) |
| 0.50 | 70.02 | 58.13 | 88% (22/25) | 76% (19/25) |
| 1.00 | 86.32 | 72.43 | 92% (23/25) | 80% (20/25) |
| 2.00 | 96.19 | 81.81 | 100% (25/25) | 88% (22/25) |

#### 1 → 0 steering

| Strength \(\alpha\) | Mean P(0) | Mean target-vertex probability | Bit-flip rate | Target-vertex mode rate |
|---|---:|---:|---:|---:|
| 0.00 | 29.26 | 18.94 | 0% (0/25) | 0% (0/25) |
| 0.05 | 34.03 | 22.04 | 16% (4/25) | 0% (0/25) |
| 0.10 | 39.10 | 25.35 | 32% (8/25) | 16% (4/25) |
| 0.25 | 54.57 | 35.46 | 76% (19/25) | 52% (13/25) |
| 0.50 | 74.19 | 48.53 | 92% (23/25) | 76% (19/25) |
| 1.00 | 89.71 | 58.82 | 96% (24/25) | 76% (19/25) |
| 2.00 | 97.29 | 62.92 | 100% (25/25) | 84% (21/25) |

Increasing intervention strength generally raises target-bit and target-vertex probability in both directions. At \(\alpha=0.5\), the preferred bit changes in 22/25 cases for 0 → 1 and 23/25 cases for 1 → 0. The requested vertex becomes most probable in 19/25 cases in each direction. Strengths of 1 and 2 correspond to perturbations as large as, or twice as large as, the original representation norm.

Control results at \(\alpha=0.5\) are:

| Direction | Intervention | Bit-flip rate | Target-vertex mode rate |
|---|---|---:|---:|
| 0 → 1 | Probe direction | 88.00% | 76.00% |
| 0 → 1 | Random directions | 16.00% | 14.67% |
| 0 → 1 | Direct output-bit direction | 92.00% | 80.00% |
| 1 → 0 | Probe direction | 92.00% | 76.00% |
| 1 → 0 | Random directions | 8.00% | 1.33% |
| 1 → 0 | Direct output-bit direction | 96.00% | 84.00% |

The probe direction substantially outperforms random perturbations of equal magnitude in both directions. Random percentages average three trials per query; these trials do not increase the number of independent queries. The direct output-bit direction achieves slightly higher rates on both outcomes in each direction, indicating that output-bit alignment remains an important explanation for the steering effect.

## 6. Interpretation and scope

The probing results support progressively more accessible vertex information across layers. Current-vertex identity transfers across codeword forms in late layers, while the model's preferred next vertex is most accurately decoded from the final layer.

Final-layer interventions demonstrate that a classifier-derived direction can causally change the next-token distribution and alter the preferred next vertex. They do not establish a vertex-specific planning mechanism independent of output-bit preference. In particular, this intervention reweights first-bit branches and cannot independently change the relative probabilities of codewords sharing the same first bit.

The study uses one checkpoint and one analysis seed, with steering evaluated on 50 selected queries: 25 for each direction. No complete walks are sampled under intervention, so the reported rates do not measure full-path validity or task success.

## Data sources

- [Current-vertex results](prefix_iid_disjoint_600k_seed0_vertex_one_fit_form_20261126/vertex_analysis.json)
- [Next-vertex and steering results](model/analyses/prefix_iid_disjoint_600k_seed0_next_vertex_fit100_20261127/results/next_vertex_analysis.json)
- [Individual steering cases](model/analyses/prefix_iid_disjoint_600k_seed0_next_vertex_fit100_20261127/results/steering_pairs.jsonl)
