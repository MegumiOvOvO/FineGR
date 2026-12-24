# FineGR (P11)

**FineGR (P11)** is a dual-route multimodal generative recommendation framework combining **Balanced Spherical Residual Quantization (U5)**, **256-dimensional prefix-specific multimodal branch prototypes**, and **prefix-conditioned personalized decoding with direct history attention and singleton self-match exclusion (SME)**.

<p align="center">
  <img src="assets/architecture_p11.png" alt="FineGR (P11) Architecture Overview" width="100%">
</p>

> **Architecture overview.** **(a)** Stage 1 (`U5`) constructs separate 4-level × 256-code text and visual prefix trees using directional spherical residual quantization, depth-1 collaborative SPPMI alignment ($\rho=0.30$), Sinkhorn balancing during training, and learnable soft residual damping $\alpha_\ell$. **(b)** Each prefix tree node stores normalized 256-D text and visual branch prototypes computed from the items in its subtree, disambiguating reused codewords across prefixes ($\mathbf{p}_{23}(\pi_1) \neq \mathbf{p}_{23}(\pi_2)$). **(c)** Stage 2 (`P11`) augments a shared T5 backbone with encoder-side multimodal history grounding, route- and depth-specific sequence-to-prototype matching ($S$), modality-specific prefix-conditioned history attention ($H$), and exact zero-parameter self-match exclusion ($R$) on seen singleton branches, normalized strictly over valid trie children.

---

## Method Summary

### 1. Stage 1 — Balanced Spherical Residual Quantization (`U5`)

Given frozen item text features (LLaMA) and visual features (ViT-L/14), FineGR trains separate modality autoencoders mapping each item to $\mathbf{r}_{i,1} \in \mathbb{R}^{64}$ and quantizes each route with $L=4$ spherical codebooks of size $K=256$:

- **Directional codeword assignment** on $\mathbb{S}^{63}$ with training-only (`seq[:-2]`) smoothed SPPMI collaborative embeddings blended at depth 1 ($\rho = 0.30$, with cold-item renormalization):
  $$s^{(r)}_{i,\ell,k} = \left\langle \frac{\mathbf{r}_{i,\ell}}{\|\mathbf{r}_{i,\ell}\|_2},\; \mathbf{e}_{\ell,k} \right\rangle, \qquad s_{i,\ell,k} = \begin{cases} (1-\rho)\,s^{(r)}_{i,1,k} + \rho\,s^C_{i,k}, & \ell = 1,\ i \in \mathcal{I}_C, \\ s^{(r)}_{i,\ell,k}, & \text{otherwise}. \end{cases}$$
- **All-layer Sinkhorn balancing** ($\epsilon=0.05$, 3 iterations during training) and periodic dead-code revival prevent codebook collapse.
- **Learnable soft residual damping** $\alpha_\ell = \sigma(a_\ell)$ (initialized at $a_\ell = 1.1$):
  $$\mathbf{d}_{i,\ell} = \alpha_\ell\big[\langle \mathbf{r}_{i,\ell}, \mathbf{e}_\ell \rangle\big]_+ \mathbf{e}_\ell, \qquad \mathbf{r}_{i,\ell+1} = \mathbf{r}_{i,\ell} - \mathbf{d}_{i,\ell}.$$
- **Collision-free disambiguation** assigns every item a unique 4-token SID on each route while preserving the 3-token prefix whenever possible.

### 2. Multimodal Prefix-Specific Branch Prototypes

For each modality $m \in \{T, V\}$, we row-normalize and center the frozen item feature matrix, compute its truncated SVD $X_m \approx U_m \Sigma_m V_m^\top$, and row-normalize $U_m \Sigma_m^{1/2}$ to obtain 256-dimensional unit vectors $\mathbf{v}_{i,m} \in \mathbb{R}^{256}$. For any prefix $\pi$ and valid next token $c \in \mathcal{C}_r(\pi)$ covering catalog subset $\mathcal{I}_r(\pi, c)$, its branch prototype is the unit-normalized subtree mean:

$$\mathbf{p}^{(r)}_{c,m}(\pi) = \operatorname{norm}\!\left(\frac{1}{|\mathcal{I}_r(\pi,c)|} \sum_{i \in \mathcal{I}_r(\pi,c)} \mathbf{v}_{i,m}\right).$$

### 3. Stage 2 — Prefix-Conditioned Personalized Decoding (`P11`)

Each historical item's four SID token embeddings are augmented with $W_{\mathrm{in}}[\mathbf{v}_{i_j,T}; \mathbf{v}_{i_j,V}]$ and contextualized by a shared T5 encoder (yielding per-item representations $\mathbf{g}_j$). At decoding step $\ell$ under prefix $\pi$, FineGR scores every valid child $c \in \mathcal{C}_r(\pi)$ by combining four explicit components:

$$z_c = z_c^{\mathrm{LM}} + z_c^{\mathrm{seq}} + z_c^{\mathrm{hist}}, \qquad P_r(c \mid H_u, \pi) = \frac{\exp(z_c)}{\sum_{c' \in \mathcal{C}_r(\pi)} \exp(z_{c'})},$$

where:
- **Vocabulary logit ($\mathrm{LM}$):** $z_c^{\mathrm{LM}} = \langle \mathbf{h}^{\mathrm{LM}}, \mathbf{w}_c \rangle$.
- **Sequence-to-prototype matching ($S$):** $z_c^{\mathrm{seq}} = \sum_{m \in \{T,V\}} \langle W^{\mathrm{seq}}_{r,\ell,m}\bar{\mathbf{h}},\, \mathbf{p}_{c,m}(\pi) \rangle$.
- **Direct modality-specific history attention ($H$) with singleton self-match exclusion ($R$):**
  $$A_{j,m} = \operatorname{softmax}_j\!\left(\frac{\langle W_m^Q(\bar{\mathbf{h}} + \mathbf{b}_{r,\ell}),\; W_m^K \operatorname{LN}(\mathbf{g}_j) \rangle}{\sqrt{d_k}}\right), \qquad \mathbf{q}^{\mathrm{hist}}_m = \sum_{j=1}^n A_{j,m}\mathbf{v}_{i_j,m},$$
  $$z_c^{\mathrm{hist}} = \sum_{m \in \{T,V\}} \gamma_{r,\ell,m}\!\left(\langle \mathbf{q}^{\mathrm{hist}}_m, \mathbf{p}_{c,m}(\pi) \rangle - \delta_{c,m}\right), \qquad \delta_{c,m} = \sum_{j:\,\mathcal{I}_r(\pi,c)=\{i_j\}} A_{j,m}\langle \mathbf{v}_{i_j,m}, \mathbf{p}_{c,m}(\pi) \rangle.$$
  Here $\gamma_{r,\ell,m} = \operatorname{softplus}(\mathbf{a}_{r,\ell,m}^\top \bar{\mathbf{h}} + b_{r,\ell,m})$. When a candidate branch is a singleton containing a previously seen history item $i_j$, $\delta_{c,m}$ removes only that item's trivial self-dot contribution while keeping the item eligible for prediction.

### 4. Dual-Route Training & Exact-Completion Inference

- **Training:** Pure 2-task dual-route negative log-likelihood (`seqrec, seqimage`) over valid prefix-tree children; two-speed AdamW (`4e-4` backbone / `1.2e-4` scoring head, `wd=0.02`, cosine decay, `4%` warmup, dropout `0.15`, up to `45` epochs, early-stopping patience `10` on dual-route validation loss). With a MQL4GRec T5 backbone (`d_model=128`), FineGR adds **626,192** scoring parameters (`9,456,784` total parameters).
- **Inference:** Trie-constrained Beam-20 search on each route independently, followed by taking the candidate union, recomputing exact complete-path probabilities $P_T(i \mid H_u)$ and $P_V(i \mid H_u)$ for every item in the union, and ranking by $\frac{1}{2} P_T(i \mid H_u) + \frac{1}{2} P_V(i \mid H_u)$.

---

## Experimental Results

### Benchmarks & Protocol

We evaluate FineGR (`P11`) across three Amazon domains totaling **81,542** test users under leave-one-out splitting (`seq[:-2]` training, `seq[-2]` validation, `seq[-1]` test; max history length `20`; previously seen items remain eligible for all models).

| Domain | Test Users | Items | U5 Raw Coll. (Text / Vision) | Resolved Coll. |
|---|---:|---:|---:|---:|
| **Video Games** (`Games`) | 42,259 | 13,839 | 2.28% / 23.00% | 0.00% / 0.00% |
| **Arts, Crafts & Sewing** (`Arts`) | 22,171 | 9,416 | 7.30% / 7.13% | 0.00% / 0.00% |
| **Musical Instruments** (`Instruments`) | 17,112 | 6,250 | 2.40% / 5.55% | 0.00% / 0.00% |
| **Pooled Total** | **81,542** | **29,505** | — | **0.00%** |

All reported confidence intervals are pointwise 95% percentile intervals from 5,000 paired bootstrap draws (`seed = 20261201`), resampling users for retrieval and clusters (item category or shared last item) for paired choice. Absolute gains are reported in percentage points (`pp`).

---

### 1. Official Full-Catalog Test Retrieval

Unfiltered RAW next-item retrieval on the test splits (primary seed `42`; generative models use dual-route Beam-20 union with exact path completion; SASRec variants rank the entire catalog by dot product; SASRec runs are unavailable for Instruments).

| Domain | Model | HR@5 | NDCG@5 | HR@10 | NDCG@10 | U20 Cov. |
|---|---|---:|---:|---:|---:|---:|
| **Games** *(42,259)* | SASRec-ID | 0.0636 | 0.0423 | 0.1003 | 0.0541 | — |
| | SASRec-MM | 0.0669 | 0.0405 | 0.1119 | 0.0550 | — |
| | MACRec | 0.0635 | 0.0415 | 0.1008 | 0.0534 | 0.1860 |
| | MQL4GRec | 0.0639 | 0.0420 | 0.1040 | 0.0549 | 0.1929 |
| | A0 (`tsbal_256d_min`) | 0.0693 | 0.0448 | 0.1133 | 0.0589 | 0.2075 |
| | P9 (`U5`, no direct history $H$) | 0.0706 | 0.0459 | 0.1152 | 0.0602 | 0.2109 |
| | **FineGR (`P11`)** | **0.0808** | **0.0540** | **0.1272** | **0.0689** | **0.2239** |
| **Arts** *(22,171)* | SASRec-ID | 0.0988 | 0.0801 | 0.1269 | 0.0891 | — |
| | SASRec-MM | 0.1010 | 0.0636 | 0.1380 | 0.0755 | — |
| | MACRec | 0.1004 | 0.0804 | 0.1278 | 0.0892 | 0.1891 |
| | MQL4GRec | 0.1090 | 0.0897 | 0.1364 | 0.0986 | 0.1967 |
| | A0 (`tsbal_256d_min`) | 0.1134 | 0.0910 | 0.1450 | 0.1011 | 0.2142 |
| | P9 (`U5`, no direct history $H$) | 0.1129 | 0.0901 | 0.1433 | 0.0999 | 0.2144 |
| | **FineGR (`P11`)** | **0.1223** | **0.1003** | **0.1544** | **0.1106** | **0.2242** |
| **Instruments** *(17,112)* | MACRec | 0.1028 | 0.0888 | 0.1259 | 0.0962 | 0.1762 |
| | MQL4GRec | 0.1140 | 0.0990 | 0.1370 | 0.1063 | 0.1943 |
| | A0 (`tsbal_256d_min`) | 0.1187 | 0.1005 | 0.1448 | 0.1088 | 0.2058 |
| | P9 (`U5`, no direct history $H$) | 0.1159 | 0.0986 | 0.1424 | 0.1071 | 0.2031 |
| | **FineGR (`P11`)** | **0.1193** | **0.1026** | **0.1464** | **0.1113** | **0.2086** |
| **Pooled** *(81,542)* | MACRec | 0.0818 | 0.0620 | 0.1134 | 0.0721 | 0.1848 |
| | MQL4GRec | 0.0867 | 0.0669 | 0.1197 | 0.0776 | 0.1942 |
| | A0 (`tsbal_256d_min`) | 0.0917 | 0.0690 | 0.1285 | 0.0809 | 0.2089 |
| | P9 (`U5`, no direct history $H$) | 0.0916 | 0.0690 | 0.1286 | 0.0808 | 0.2102 |
| | **FineGR (`P11`)** | **0.1002** | **0.0768** | **0.1386** | **0.0891** | **0.2208** |

**Paired User-Bootstrap NDCG@10 Gains (`FineGR (P11) − Baseline`, pp [95% CI]):**

| Domain | vs. MQL4GRec | vs. MACRec | vs. `tsbal_256d_min` | vs. P9 | vs. SASRec-MM |
|---|---:|---:|---:|---:|---:|
| **Games** | `+1.40 [+1.26, +1.55]` | `+1.55 [+1.40, +1.69]` | `+1.00 [+0.87, +1.13]` | `+0.87 [+0.74, +0.99]` | `+1.39 [+1.24, +1.54]` |
| **Arts** | `+1.20 [+1.01, +1.39]` | `+2.14 [+1.93, +2.34]` | `+0.95 [+0.77, +1.12]` | `+1.07 [+0.91, +1.23]` | `+3.51 [+3.28, +3.74]` |
| **Instruments** | `+0.50 [+0.31, +0.68]` | `+1.51 [+1.30, +1.73]` | `+0.25 [+0.07, +0.41]` | `+0.42 [+0.28, +0.57]` | — |
| **Pooled** *(+14.93% vs. MQL4GRec)* | **`+1.16 [+1.06, +1.26]`** | **`+1.70 [+1.60, +1.81]`** | **`+0.83 [+0.74, +0.92]`** | **`+0.83 [+0.75, +0.91]`** | — |

---

### 2. Multi-Seed Training Stability (`seeds ∈ {42, 2024, 2025}`)

Holding the U5 indices, prototypes, and selection rule fixed, we retrain the FineGR (`P11`) generator across three independent seeds. All 9 domain-level runs exceed MQL4GRec on every metric.

| Domain | Seed 42 | Seed 2024 | Seed 2025 | NDCG@10 Mean ± SD | HR@10 Mean ± SD | U20 Mean ± SD |
|---|---:|---:|---:|---:|---:|---:|
| **Games** | 0.06889 | 0.06887 | 0.06900 | `0.06892 ± 0.00007` | `0.12692 ± 0.00041` | `0.22412 ± 0.00075` |
| **Arts** | 0.11059 | 0.11175 | 0.10928 | `0.11054 ± 0.00124` | `0.15432 ± 0.00178` | `0.22340 ± 0.00169` |
| **Instruments** | 0.11133 | 0.11268 | 0.11206 | `0.11202 ± 0.00068` | `0.14723 ± 0.00079` | `0.20931 ± 0.00087` |
| **Pooled** | **0.08913** | **0.08972** | **0.08899** | **`0.08928 ± 0.00039`** | **`0.13863 ± 0.00026`** | **`0.22081 ± 0.00016`** |

---

### 3. Retrieval Gain Decomposition (Coverage vs. Shared-Coverage)

Decomposing the `+1.158 pp` pooled test NDCG@10 gain of FineGR (`P11`, seed 42) over MQL4GRec by whether the target falls inside both systems' Beam-20 unions or only one system's union (each cell sums per-user deltas divided by total domain users):

| Domain | Both Covered (Users) | Both Covered Contrib. | Exclusive Net (FineGR / MQL Only) | Exclusive Net Contrib. | Total Δ NDCG@10 (pp) |
|---|---:|---:|---:|---:|---:|
| **Games** | 6,285 | `+0.660 pp` | 3,178 / 1,867 | `+0.743 pp` | `+1.403 pp` |
| **Arts** | 3,591 | `+0.466 pp` | 1,380 / 771 | `+0.732 pp` | `+1.198 pp` |
| **Instruments** | 2,752 | `+0.131 pp` | 817 / 573 | `+0.368 pp` | `+0.499 pp` |
| **Pooled** *(81,542)* | **12,628** | **`+0.496 [+0.415, +0.577]`** | **5,375 / 3,211** | **`+0.661 [+0.601, +0.721]`** | **`+1.158 [+1.060, +1.259]`** |

---

### 4. Controlled Personalized Choice on Matched Validation Pairs

To decouple personalized discrimination from beam coverage, we pair validation users $(u, v)$ whose next items $(i, j)$ share the same category, have a training frequency ratio $\le 1.33$, and have zero appearance or co-occurrence with either user's visible 20-item history (`Games`: 4,644 pairs; `Arts`: 3,606 pairs). Both items are scored directly for both users without beam search, reporting bidirectional accuracy $\mathrm{BiAcc} = \frac{1}{2}[w(\Delta_u) + w(-\Delta_v)]$ (tie threshold $10^{-6}$ on log-score margins for generative models and dot products for SASRec), strict Both-Correct (`C`), and Both-Wrong (`W`, lower is better).

| Model | Games BiAcc (%) | Games C / W (%) | Games P11 − Row [95% CI] | Arts BiAcc (%) | Arts C / W (%) | Arts P11 − Row [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| TIGER | 60.99 | 32.75 / 10.77 | `+7.69 [+6.41, +8.85]` | 57.43 | 27.93 / 13.06 | `+4.95 [+3.66, +6.12]` |
| PCTX | 62.65 | 31.37 / **6.07** | `+6.03 [+5.05, +6.91]` | 58.07 | 28.92 / 12.78 | `+4.31 [+2.97, +5.59]` |
| MQL4GRec | 64.37 | 38.72 / 9.97 | `+4.31 [+3.14, +5.34]` | 59.53 | 32.06 / 13.01 | `+2.86 [+1.67, +3.96]` |
| SASRec-ID | 64.00 | 40.33 / 12.34 | `+4.68 [+3.24, +5.92]` | 59.41 | 33.11 / 14.28 | `+2.97 [+1.72, +4.23]` |
| SASRec-MM | **70.70** | **49.83** / 8.42 | `-2.02 [-3.10, -1.15]` | **64.21** | **39.46** / **11.04** | `-1.83 [-3.08, -0.59]` |
| **FineGR (`P11`)** | 68.68 | 46.15 / 8.79 | — | 62.38 | 36.47 / 11.70 | — |

Across 3 training seeds, FineGR achieves `68.37 ± 0.37%` BiAcc on Games and `62.25 ± 0.15%` on Arts, leading all generative baselines (`+4.31 pp` over MQL4GRec on Games, `+2.86 pp` on Arts), while the discriminative multimodal model SASRec-MM retains an advantage on fixed-pair scoring despite trailing FineGR in full-catalog retrieval.

On a separate **shared-last-item cohort** (where a last-item-only co-occurrence baseline scores exactly `50.0%`), FineGR reaches `59.02%` BiAcc on Games (`2,689` pairs; `+2.70 [+1.46, +3.91]` pp vs. PCTX) and `54.17%` on Arts (`516` pairs; `-1.65 [-4.35, +1.16]` pp vs. PCTX).

---

### 5. Component Ablations on Fixed `U5` Index

Retraining the generator from the same pretrained backbone, U5 index, training budget, and seed (`42`) while toggling sequence-to-prototype matching ($S$), direct history matching ($H$), and singleton self-match exclusion ($R$):

| Variant | $S$ | $H$ | $R$ (SME) | Games Test NDCG@10 | Games Val BiAcc (%) | Arts Test NDCG@10 | Arts Val BiAcc (%) |
|---|:-:|:-:|:-:|---:|---:|---:|---:|
| Valid-Trie `LM` only | off | off | off | 0.05849 | 66.45 | 0.10072 | 61.47 |
| `P9` (`LM + S`) | on | off | off | 0.06022 | 67.82 | 0.09989 | 62.13 |
| `P10` (`LM + S + H`, no SME) | on | on | off | 0.05929 | 68.48 | 0.09873 | **62.55** |
| `P11` without $S$ (`LM + H - R`) | off | on | on | **0.06890** | 67.37 | **0.11130** | 62.33 |
| **FineGR (`P11`, `LM + S + H - R`)** | **on** | **on** | **on** | 0.06889 | **68.68** | 0.11059 | 62.38 |

- **$H - R$ drives the retrieval gain** (`+0.87 [+0.74, +0.99]` pp on Games and `+1.07 [+0.91, +1.23]` pp on Arts over `P9`). Removing $R$ (`P10`) lowers unfiltered retrieval back to `0.05929 / 0.09873` due to self-matching on previously seen items, while leaving matched-pair BiAcc (which excludes previously seen targets) essentially unchanged (`+0.20` / `-0.17` pp).
- **$S$ strengthens fine-grained matched-pair discrimination** on Games (`+1.31 [+0.60, +1.99]` pp BiAcc over `LM + H - R`).

---

### 6. Local vs. Global Prototypes & Sensitivity Analyses

#### Local (Prefix-Specific) vs. Global Codeword Prototypes

Comparing prefix-specific branch prototypes (`Local`, FineGR `P11`) against prefix-independent codeword prototypes (`Global`), both trained with the same singleton correction $R$:

| Outcome (`Local − Global`, pp [95% CI]) | Games (3 seeds) | Arts (3 seeds) | Instruments (1 seed) |
|---|---:|---:|---:|
| Test NDCG@10 | `+0.517 [+0.434, +0.601]` | `+0.511 [+0.424, +0.601]` | `+0.027 [-0.082, +0.136]` |
| Validation NDCG@10 | `+0.564 [+0.479, +0.650]` | `+0.482 [+0.382, +0.583]` | `-0.170 [-0.283, -0.057]` |
| Validation NDCG@10 (frozen, $R$ disabled) | `-0.382 [-0.457, -0.307]` | `-0.909 [-1.009, -0.808]` | `-1.024 [-1.159, -0.887]` |
| Fused BiAcc (all matched pairs) | `+0.983 [+0.439, +1.489]` | `-0.129 [-0.694, +0.382]` | `+0.577 [-0.540, +1.675]` |

#### Dual-Route Fusion Weight Sensitivity (3-Seed Validation NDCG@10)

Re-ranking the fixed Beam-20 union by $w\,P_T(i \mid H_u) + (1-w)\,P_V(i \mid H_u)$ across all three seeds shows uniform $w = 0.5$ is consistently near-optimal across every domain (within `0.03 pp` of the per-domain grid maximum) while strongly beating either single route ($w=0$ or $w=1$):

| Domain | $w=0.0$ (Vision) | $w=0.4$ | **$w=0.5$ (Default)** | $w=0.6$ | $w=1.0$ (Text) | Best vs. $w=0.5$ (pp [95% CI]) |
|---|---:|---:|---:|---:|---:|---:|
| **Games** | 0.07086 | 0.07580 | **0.07618** | 0.07593 | 0.07194 | `w=0.5` (reference) |
| **Arts** | 0.11484 | 0.12266 | **0.12321** | 0.12336 | 0.11928 | `+0.015 [-0.016, +0.047]` (`w=0.6`) |
| **Instruments** | 0.12679 | 0.13023 | **0.12995** | 0.12979 | 0.12662 | `+0.028 [-0.005, +0.061]` (`w=0.4`) |

---

## Repository Structure

```text
FineGR/
├── assets/
│   └── architecture_p11.png      # FineGR (P11) architecture overview
├── finegr/
│   ├── tokenizer.py              # Stage 1 (U5): Balanced Spherical RQ-VAE + D1 SPPMI + disambiguation
│   ├── prototypes.py             # 256-D soft-whitened SVD multimodal item representations
│   ├── trie.py                   # Vectorized prefix Trie, branch prototypes & singleton SME buffers
│   ├── model.py                  # Stage 2 (P11): FineGRHead & FineGRT5 (train, exact scoring, KV beam search)
│   ├── data.py                   # Self-contained DualCatalog, SeqRecDataset & FineGRCollator
│   ├── metrics.py                # Exact tie-averaged HR/NDCG, target-macro, BiAcc/MatchAcc & bootstrap CIs
│   ├── train_tokenizer.py        # CLI: Stage 1 U5 tokenizer training
│   ├── train.py                  # CLI: Stage 2 FineGR (P11) dual-route training
│   ├── evaluate.py               # CLI: Frozen dual-route Beam-20 union exact-completion evaluation
│   └── utils.py                  # Seeding, device selection, safe normalization & hashing
├── scripts/
│   ├── run_stage1_tokenizer.sh   # Stage 1 U5 launch script
│   ├── run_stage2_train.sh       # Stage 2 P11 launch script (exact paper hyperparameters)
│   └── run_eval.sh               # Frozen test/valid evaluation script
├── tests/
│   └── test_finegr_p11.py        # CPU unit & end-to-end verification suite
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### Installation

```bash
pip install -r requirements.txt
pip install -e .
```

### Expected Data Format

Place each domain under `data/<Dataset>/` following the standard MQL4GRec / TIGER layout:

- `<Dataset>.inter.json`: JSON mapping user IDs to chronological lists of zero-based integer item IDs (`{"0": [12, 45, 7, ...], ...}`).
- `<Dataset>.emb-llama-td.npy`: Frozen text embeddings of shape `(num_items, D_T)`.
- `<Dataset>.emb-ViT-L-14.npy`: Frozen visual embeddings of shape `(num_items, D_V)`.

### Stage 1: Train the `U5` Balanced Spherical Tokenizer

```bash
python -m finegr.train_tokenizer \
  --dataset Games \
  --text-emb data/Games/Games.emb-llama-td.npy \
  --vision-emb data/Games/Games.emb-ViT-L-14.npy \
  --inter-json data/Games/Games.inter.json \
  --output-dir outputs/u5/Games \
  --epochs 200 --batch-size 512 --d1-collab-beta 0.30 --seed 2024
```

This exports collision-free `Games.index_text.json`, `Games.index_vision.json`, and `Games.u5_report.json`.

### Stage 2: Train FineGR (`P11`)

```bash
python -m finegr.train \
  --inter-json data/Games/Games.inter.json \
  --text-index outputs/u5/Games/Games.index_text.json \
  --vision-index outputs/u5/Games/Games.index_vision.json \
  --text-emb data/Games/Games.emb-llama-td.npy \
  --vision-emb data/Games/Games.emb-ViT-L-14.npy \
  --pretrained-model checkpoints/mql4grec_pretrain \
  --output-dir outputs/p11/Games_seed42 \
  --variant p11 --proto-dim 256 --svd-power 0.5 \
  --epochs 45 --patience 10 --batch-size 256 --grad-accum 2 \
  --learning-rate 4e-4 --scoring-lr 1.2e-4 --weight-decay 0.02 \
  --warmup-ratio 0.04 --dropout 0.15 --bf16 --seed 42
```

Use `--variant p10` (no SME), `--variant p9` (no direct history attention), or `--disable-seq-proto` ($S$ off) to reproduce the component ablations.

### Evaluation

```bash
python -m finegr.evaluate \
  --checkpoint outputs/p11/Games_seed42 \
  --inter-json data/Games/Games.inter.json \
  --text-index outputs/u5/Games/Games.index_text.json \
  --vision-index outputs/u5/Games/Games.index_vision.json \
  --text-emb data/Games/Games.emb-llama-td.npy \
  --vision-emb data/Games/Games.emb-ViT-L-14.npy \
  --split test --beams 20 --fusion-weight 0.5 \
  --output outputs/p11/Games_seed42/eval_test.json
```

### Verification Tests

Run the self-contained CPU test suite (verifies U5 quantization & disambiguation, 256-D SVD prototypes, exact `626,192` scoring parameter count, exact trie probability mass $\sum_i P(i|H_u)=1$, analytical SME exclusion `P11` vs. `P10`, cached vs. uncached beam search parity with `score_items_exact`, and checkpoint reload evaluation):

```bash
python -m tests.test_finegr_p11
```

---

## License

This project is released under the [MIT License](LICENSE).
