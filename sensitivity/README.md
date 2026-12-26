# Hyperparameter sensitivity

We varied one parameter at a time on Games (42,259 users) and Arts (22,171 users). The index seed was 2024 and the recommender seed was 42. We kept the original defaults for the main comparison. Instruments was outside the scope of these sweeps.

| Parameter | Values evaluated | Default | Evaluation |
|---|---|---:|---|
| First-level collaborative weight ρ | 0, 0.1, 0.2, 0.3, 0.4, 0.5 | 0.30 | Validation and test |
| Sinkhorn temperature ε | 0.01, 0.025, 0.05, 0.1, 0.2 | 0.05 | Validation and test |
| Commitment loss weight β_commit | 0.05, 0.1, 0.25, 0.5, 1 | 0.25 | Validation and test |
| Beam width B per route | 5, 10, 20, 40 | 20 | Validation |
| Self-match correction multiplier β | 0, 0.5, 1, 1.5, 2 | 1 | Validation |
| Prototype dimension d per modality | 64, 128, 256, 512 | 256 | Validation |

## Index construction

For each new configuration we rebuilt both indexes and fine-tuned the recommender from the same pretrained backbone. We selected checkpoints on validation data and froze them before test evaluation. The three curves share one default per domain, giving 28 distinct configurations across the 32 plotted points. Open circles mark the defaults. Horizontal spacing indicates grid order.

![Test NDCG@10 by index parameter with common scales within each domain](u5_test_aligned.png)

| Domain | Default test NDCG@10 | Range for ρ | Range for ε | Range for β_commit |
|---|---:|---:|---:|---:|
| Games | 0.068893 | 0.005259 | 0.001853 | 0.002302 |
| Arts | 0.110587 | 0.004566 | 0.000613 | 0.003282 |

Each range is the highest minus the lowest raw NDCG@10 on the tested grid. **ρ produced the largest range in both domains.** Setting ρ to zero removes the collaborative score from first-level code assignment while keeping the collaborative loss. Compared with ρ = 0.30, union recall fell by 1.19 percentage points on Games and 0.78 on Arts. NDCG@10 changed in opposite directions across the two domains.

At ε = 0.025 and 0.1, test NDCG@10 stayed within 0.00054 of the default in both domains. Reducing β_commit from 0.25 to 0.05 changed NDCG@10 by −0.00077 on Games and +0.00207 on Arts.

[Validation and test side by side](u5_comparison.csv) · [Unique configurations](u5_unique.csv) · [Grid summaries](u5_summary.csv) · [Test metrics](u5_test_points.csv) · [Validation metrics](u5_points.csv)

[Union recall on test](u5_test_union.png) · [Validation NDCG@10](u5_ndcg10.png) · [Validation pair accuracy](u5_biacc.png)

## Retrieval and scoring on validation data

### Beam width

We ran full trie search on each route at each width and completed both path scores for every item in the union. At B = 5, over 82% of users in each domain had fewer than ten candidates. Increasing B from 20 to 40 raised union recall from 24.51% to 33.50% on Games and from 25.26% to 32.10% on Arts. NDCG@10 changed by about +0.001 percentage points in both domains, with both intervals spanning zero. End-to-end latency rose by 33–35%. The benchmark used 2,048 users per domain, batch size 16 and three repeats on a shared RTX 3090. Other workloads may affect absolute times.

![Validation ranking and coverage by beam width](beam_accuracy_coverage.png)

[Accuracy and timings](beam.csv) · [Search diagnostics](beam_diagnostics.csv) · [Accuracy versus latency](beam_pareto.png)

### Self-match correction

We varied β in `LM + S + H − βR` at inference with the same frozen model. This diagnostic multiplier is distinct from the tokenizer commitment weight. Neither validation split contains a target seen in its user history. Moving from β = 1 to 2 raised unfiltered NDCG@10 by 0.295 percentage points on Games and 0.242 on Arts. After removing seen items from each generated union, NDCG@10 declined at β = 2 in both domains. The paired comparison on unseen items varied by less than 0.11 percentage points across the grid. These results leave the effect on repeat purchases open.

![Validation accuracy and seen-item rates by correction strength](beta_sensitivity.png)

[Correction metrics and paired intervals](correction.csv)

### Prototype dimension

We held the discrete trees, pretrained initialization and SVD exponent (0.5) fixed, then fine-tuned each non-default dimension separately. Going from 256 to 512 dimensions improved validation NDCG@10 by 0.090 percentage points on Games and 0.180 on Arts. The scoring head grew from 626,192 to 1,216,016 parameters, so this comparison measures both representation size and scoring capacity.

![Validation ranking and matched-pair accuracy by prototype dimension](proto_dim_sensitivity.png)

[Dimension and capacity metrics](dimension.csv) · [Matched-pair breakdown](plan_a_fork_table.csv)

## Reading and checking the tables

Raw scores are fractions. Columns ending in `_pp` give percentage points. Deltas compare a setting with its domain default. Retrieval intervals use 5,000 paired user bootstrap samples. The 95% intervals are pointwise and exclude variation across training seeds. BiAcc measures bidirectional accuracy on fixed validation pairs (4,644 Games and 3,606 Arts). The fusion-weight sweep is in [Section 6 of the main results](../README.md).

Run `python sensitivity/verify.py` from the repository root to check the grids, shared defaults, reported ranges and validation/test alignment in these aggregate tables. The check requires only the Python standard library. It does not run model inference.
