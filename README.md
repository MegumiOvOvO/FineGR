# FineGR

[Hyperparameter sensitivity](sensitivity/README.md) · [Model](finegr/model.py) · [Index construction](finegr/tokenizer.py) · [Training](finegr/train.py) · [Evaluation](finegr/evaluate.py)

FineGR learns two semantic indexes for text and images. A shared T5 generator scores valid continuations using prefix-specific prototypes and user history. Inference combines the candidates from both routes and completes both path scores before ranking.

## Running FineGR

Use Python 3.10+ and Bash. The code release includes training and evaluation scripts. Supply the interactions, item embeddings and pretrained T5 backbone with its tokenizer separately. For example, place the following files under `data/Games/` with item IDs aligned to embedding rows.

- `Games.inter.json` maps user IDs to chronological lists of item IDs.
- `Games.emb-llama-td.npy` and `Games.emb-ViT-L-14.npy` hold the text and image matrices.

```bash
python -m pip install -r requirements.txt pytest
python -m pytest -q
bash scripts/run_stage1_tokenizer.sh Games ./data ./outputs/u5
bash scripts/run_stage2_train.sh Games ./data ./outputs/u5 ./checkpoints/mql4grec_pretrain ./outputs/p11 42
bash scripts/run_eval.sh Games ./data ./outputs/u5 ./outputs/p11/Games_seed42 valid
bash scripts/run_eval.sh Games ./data ./outputs/u5 ./outputs/p11/Games_seed42 test
```

## Results

Experimental results for **FineGR** across three Amazon domains (`81,542` test users total: `Games` 42,259, `Arts` 22,171, `Instruments` 17,112) under leave-one-out splitting (`max_his_len = 20`, unfiltered evaluation with previously seen items remaining eligible). Primary comparisons use `seed = 42`. Brackets report pointwise 95% percentile intervals from 5,000 paired bootstrap draws (`seed = 20261201`), in percentage points (`pp`).

---

## 1. Full-Catalog Test Retrieval

Generative models use dual-route Beam-20 union with exact path completion; SASRec variants rank the full catalog by dot product (unavailable on Instruments).

| Domain | Model | HR@5 | NDCG@5 | HR@10 | NDCG@10 | U20 |
|---|---|---:|---:|---:|---:|---:|
| **Games** *(42,259)* | SASRec-ID | 0.0636 | 0.0423 | 0.1003 | 0.0541 | — |
| | SASRec-MM | 0.0669 | 0.0405 | 0.1119 | 0.0550 | — |
| | MACRec | 0.0635 | 0.0415 | 0.1008 | 0.0534 | 0.1860 |
| | MQL4GRec | 0.0639 | 0.0420 | 0.1040 | 0.0549 | 0.1929 |
| | **FineGR** | **0.0808** | **0.0540** | **0.1272** | **0.0689** | **0.2239** |
| **Arts** *(22,171)* | SASRec-ID | 0.0988 | 0.0801 | 0.1269 | 0.0891 | — |
| | SASRec-MM | 0.1010 | 0.0636 | 0.1380 | 0.0755 | — |
| | MACRec | 0.1004 | 0.0804 | 0.1278 | 0.0892 | 0.1891 |
| | MQL4GRec | 0.1090 | 0.0897 | 0.1364 | 0.0986 | 0.1967 |
| | **FineGR** | **0.1223** | **0.1003** | **0.1544** | **0.1106** | **0.2242** |
| **Instruments** *(17,112)* | MACRec | 0.1028 | 0.0888 | 0.1259 | 0.0962 | 0.1762 |
| | MQL4GRec | 0.1140 | 0.0990 | 0.1370 | 0.1063 | 0.1943 |
| | **FineGR** | **0.1193** | **0.1026** | **0.1464** | **0.1113** | **0.2086** |
| **Pooled** *(81,542)* | MACRec | 0.0818 | 0.0620 | 0.1134 | 0.0721 | 0.1848 |
| | MQL4GRec | 0.0867 | 0.0669 | 0.1197 | 0.0776 | 0.1942 |
| | **FineGR** | **0.1002** | **0.0768** | **0.1386** | **0.0891** | **0.2208** |

**Paired Test NDCG@10 Gains (`FineGR − Baseline`, pp [95% CI]):**

| Domain | vs. MQL4GRec | vs. MACRec | vs. SASRec-ID | vs. SASRec-MM |
|---|---:|---:|---:|---:|
| **Games** | `+1.40 [+1.26, +1.55]` | `+1.55 [+1.40, +1.69]` | `+1.48 [+1.33, +1.64]` | `+1.39 [+1.24, +1.54]` |
| **Arts** | `+1.20 [+1.01, +1.39]` | `+2.14 [+1.93, +2.34]` | `+2.15 [+1.92, +2.38]` | `+3.51 [+3.28, +3.74]` |
| **Instruments** | `+0.50 [+0.31, +0.68]` | `+1.51 [+1.30, +1.73]` | — | — |
| **Pooled** | **`+1.16 [+1.06, +1.26]`** | **`+1.70 [+1.60, +1.81]`** | — | — |

---

## 2. Multi-Seed Stability (`seeds ∈ {42, 2024, 2025}`)

| Domain | Seed 42 | Seed 2024 | Seed 2025 | NDCG@10 Mean ± SD | HR@10 Mean ± SD | U20 Mean ± SD |
|---|---:|---:|---:|---:|---:|---:|
| **Games** | 0.06889 | 0.06887 | 0.06900 | `0.06892 ± 0.00007` | `0.12692 ± 0.00041` | `0.22412 ± 0.00075` |
| **Arts** | 0.11059 | 0.11175 | 0.10928 | `0.11054 ± 0.00124` | `0.15432 ± 0.00178` | `0.22340 ± 0.00169` |
| **Instruments** | 0.11133 | 0.11268 | 0.11206 | `0.11202 ± 0.00068` | `0.14723 ± 0.00079` | `0.20931 ± 0.00087` |
| **Pooled** | **0.08913** | **0.08972** | **0.08899** | **`0.08928 ± 0.00039`** | **`0.13863 ± 0.00026`** | **`0.22081 ± 0.00016`** |

---

## 3. Coverage Decomposition (`FineGR − MQL4GRec`, Test NDCG@10)

| Domain | Both Covered (Users) | Both Covered Contrib. | Exclusive Net (FineGR / MQL Only) | Exclusive Net Contrib. | Total Δ (pp) |
|---|---:|---:|---:|---:|---:|
| **Games** | 6,285 | `+0.660 pp` | 3,178 / 1,867 | `+0.743 pp` | `+1.403 pp` |
| **Arts** | 3,591 | `+0.466 pp` | 1,380 / 771 | `+0.732 pp` | `+1.198 pp` |
| **Instruments** | 2,752 | `+0.131 pp` | 817 / 573 | `+0.368 pp` | `+0.499 pp` |
| **Pooled** *(81,542)* | **12,628** | **`+0.496 [+0.415, +0.577]`** | **5,375 / 3,211** | **`+0.661 [+0.601, +0.721]`** | **`+1.158 [+1.060, +1.259]`** |

---

## 4. Controlled Choice on Matched Validation Pairs

Same-category targets with training frequency ratio $\le 1.33$ and zero visible-history co-occurrence (`Games`: 4,644 pairs; `Arts`: 3,606 pairs). `C` = Both Correct, `W` = Both Wrong (lower is better), category-clustered 95% CIs.

| Model | Games BiAcc (%) | Games C / W (%) | Games FineGR − Row [95% CI] | Arts BiAcc (%) | Arts C / W (%) | Arts FineGR − Row [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| TIGER | 60.99 | 32.75 / 10.77 | `+7.69 [+6.41, +8.85]` | 57.43 | 27.93 / 13.06 | `+4.95 [+3.66, +6.12]` |
| PCTX | 62.65 | 31.37 / **6.07** | `+6.03 [+5.05, +6.91]` | 58.07 | 28.92 / 12.78 | `+4.31 [+2.97, +5.59]` |
| MQL4GRec | 64.37 | 38.72 / 9.97 | `+4.31 [+3.14, +5.34]` | 59.53 | 32.06 / 13.01 | `+2.86 [+1.67, +3.96]` |
| SASRec-ID | 64.00 | 40.33 / 12.34 | `+4.68 [+3.24, +5.92]` | 59.41 | 33.11 / 14.28 | `+2.97 [+1.72, +4.23]` |
| SASRec-MM | **70.70** | **49.83** / 8.42 | `-2.02 [-3.10, -1.15]` | **64.21** | **39.46** / **11.04** | `-1.83 [-3.08, -0.59]` |
| **FineGR** | 68.68 | 46.15 / 8.79 | — | 62.38 | 36.47 / 11.70 | — |

3-seed `FineGR` BiAcc: `68.37 ± 0.37%` (Games), `62.25 ± 0.15%` (Arts).

---

## 5. Component Ablations on Fixed Index (`seed = 42`)

$S$: sequence-to-prototype matching; $H$: direct history matching; $R$: singleton self-match correction.

| Variant | $S$ | $H$ | $R$ | Games Test NDCG@10 | Games Val BiAcc (%) | Arts Test NDCG@10 | Arts Val BiAcc (%) |
|---|:-:|:-:|:-:|---:|---:|---:|---:|
| Valid-Trie LM only | off | off | off | 0.05849 | 66.45 | 0.10072 | 61.47 |
| LM + $S$ | on | off | off | 0.06022 | 67.82 | 0.09989 | 62.13 |
| LM + $S$ + $H$ (w/o $R$) | on | on | off | 0.05929 | 68.48 | 0.09873 | **62.55** |
| LM + $H$ − $R$ (w/o $S$) | off | on | on | **0.06890** | 67.37 | **0.11130** | 62.33 |
| **FineGR (Full)** | **on** | **on** | **on** | 0.06889 | **68.68** | 0.11059 | 62.38 |

---

## 6. Prototype Scope & Fusion Weight Sensitivity

**Local (Prefix-Specific) vs. Global Prototypes (`Local − Global`, pp [95% CI]):**

| Outcome | Games (3 seeds) | Arts (3 seeds) | Instruments (1 seed) |
|---|---:|---:|---:|
| Test NDCG@10 | `+0.517 [+0.434, +0.601]` | `+0.511 [+0.424, +0.601]` | `+0.027 [-0.082, +0.136]` |
| Validation NDCG@10 | `+0.564 [+0.479, +0.650]` | `+0.482 [+0.382, +0.583]` | `-0.170 [-0.283, -0.057]` |
| Validation NDCG@10 (frozen, $R$ disabled) | `-0.382 [-0.457, -0.307]` | `-0.909 [-1.009, -0.808]` | `-1.024 [-1.159, -0.887]` |
| Fused BiAcc (all matched pairs) | `+0.983 [+0.439, +1.489]` | `-0.129 [-0.694, +0.382]` | `+0.577 [-0.540, +1.675]` |

**Dual-Route Fusion Weight $w$ (3-Seed Validation NDCG@10, $w P_T + (1-w) P_V$):**

| Domain | $w=0.0$ | $w=0.4$ | **$w=0.5$** | $w=0.6$ | $w=1.0$ | Best vs. $w=0.5$ (pp [95% CI]) |
|---|---:|---:|---:|---:|---:|---:|
| **Games** | 0.07086 | 0.07580 | **0.07618** | 0.07593 | 0.07194 | `w=0.5` (ref) |
| **Arts** | 0.11484 | 0.12266 | **0.12321** | 0.12336 | 0.11928 | `+0.015 [-0.016, +0.047]` (`w=0.6`) |
| **Instruments** | 0.12679 | 0.13023 | **0.12995** | 0.12979 | 0.12662 | `+0.028 [-0.005, +0.061]` (`w=0.4`) |
