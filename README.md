# Core-Anchored Minimum Description Length (CA-MDL)

**Bounding Recursive Distributional Collapse and Minority Tail Erosion in Iterative Synthetic Data Pipelines**

*Author:* Helena de Almeida Gama, M.S. in Data Science, Felician University (CS-675: Advanced Data Mining)

## Overview

When generative models train recursively across generations ($t_0 \to t_5$) on compressed synthetic outputs, classical **Minimum Description Length (MDL)** penalizes low-density boundary observations, inducing **Model Autophagy Disorder (MAD)** and erasing rare minority classes.

**CA-MDL** bounds cumulative distributional drift by coupling organic BIC-selected mixture compression with stratified real-core geometric anchors bounded under the **1-Wasserstein metric ($W_1$)** and a **Shannon differential entropy** floor.

## Key Empirical Results ($N = 15$ Seeds, 30D Breast Cancer Wisconsin, 5% Rare Class)

Evaluated via **Train-on-Synthetic, Test-on-Real (TSTR)** at generation $t_5$:

| Method | $W_1$ Distortion ($\downarrow$) | Diff. Entropy [nats] ($\uparrow$) | TSTR Minority Recall ($\uparrow$) | TSTR Macro-F1 ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: |
| **Real Baseline ($t_0$)** | $0.0000 \pm 0.0000$ | $1.9427 \pm 0.0389$ | $0.7281 \pm 0.0714$ | $0.8801 \pm 0.0320$ |
| **Standard MDL ($t_5$)** | $2.2481 \pm 0.4675$ | $2.2663 \pm 0.0659$ | $0.4979 \pm 0.1574$ | $0.7573 \pm 0.1095$ |
| **K-Means++ Coreset ($t_5$)** | $5.8294 \pm 1.7525$ | $1.3403 \pm 0.0579$ | $0.8448 \pm 0.0569$ | $0.8972 \pm 0.0345$ |
| **CA-MDL ($t_5$, Proposed)** | **$1.8312 \pm 0.4522$** | **$2.1612 \pm 0.0614$** | **$0.6740 \pm 0.1017$** | **$0.8546 \pm 0.0497$** |

* **68.6% lower distributional distortion** than K-Means++ coresets (Wilcoxon $p = 6.10 \times 10^{-5}$).
* **92.6% preservation** of human-baseline rare-class recall ($0.6740$ vs. $0.7281$; $+35.4\%$ over Standard MDL, $p = 9.71 \times 10^{-4}$).
* **97.1% preservation** of baseline Macro-F1 ($0.8546$ vs. $0.8801$; $p = 1.22 \times 10^{-4}$ vs. Standard MDL).

## Repository Files

* `ca_mdl_experiment.py` — Complete multi-seed simulation, TSTR evaluation, Wilcoxon statistical tests, and metric logging.
* `requirements.txt` — Python dependencies for exact reproducibility.
* `CITATION.cff` — Academic citation metadata.
* `fig1_tstr_trajectories.png` — Multi-metric trajectories across $t_0 \to t_5$ ($N = 15$ seeds).
* `fig2_t5_tradeoff_comparison.png` — Generation $t_5$ rare-class recall vs. Macro-F1 trade-off.
* `fig3_pca_cluster_map.png` — 2D PCA manifold projection of real baseline, Standard MDL, K-Means++ mode collapse, and CA-MDL preservation.

## Reproducibility

```bash
pip install -r requirements.txt
python ca_mdl_experiment.py
