# Telematics-Based Driver Risk Tier Model

## Overview

This repository implements a telematics-based **driver risk classification** system for insurance pricing.  Using raw in-vehicle sensor data collected during real trips, each insured driver is assigned to one of **six ordered risk tiers** (Tier 1 = safest / lowest expected loss, Tier 6 = highest expected loss).  The tier is then used as an additional rating factor in a **Gamma Generalised Linear Model (GLM)** that predicts individual claim amounts.

The pipeline is designed to be transparent, auditable, and compliant with insurance regulatory requirements.

---

## Pipeline Summary

```
Raw Telematics Data
      │
      ▼
Feature Engineering (Quantile Vectors + PCA)
      │
      ▼
Semi-Supervised GMM → Ridge  →  Tier Assignment (6 tiers)
      │
      ▼
Gamma-GLM  →  Predicted Claim Amount
```

---

## Step-by-Step Description

### 1. Raw Telematics Data

Each trip record contains timestamped readings from the vehicle's on-board sensors:

| Signal | Description |
|---|---|
| `gps_speed_kph` | GPS-measured vehicle speed (km/h) |
| `x`, `y`, `z` | Three-axis accelerometer (g-force) |
| `rpm` | Engine RPM |
| `engine_load` | Engine load (%) |
| `throttle_pos` | Throttle position (%) |
| `kmpl` | Instantaneous fuel efficiency (km/L) |

### 2. Feature Engineering - Quantile-Vector Encoding

Rather than summarising each signal with a single statistic (e.g. mean speed), the **entire distribution** of each signal is captured per driver using a 21-point quantile grid: 0%, 5%, 10%, …, 100%.  This gives 21 features per signal × 9 signals + 1 trip-count feature = **190 features per driver**.

**Why quantiles?**  A single mean value cannot distinguish, for example, a driver who occasionally drives very fast from one who drives at a consistently moderate speed.  The full quantile vector preserves the shape of the distribution, allowing the model to identify risky tail behaviour.

### 3. Dimensionality Reduction - PCA

The 190-dimensional quantile feature matrix is standardised (zero mean, unit variance) and reduced to **10 principal components (PCs)** using Principal Component Analysis (PCA).

**Interpreting the PCA components for regulators:**

PCA finds linear combinations of the original 190 quantile features that capture the most variance across drivers.  The components are not individually labelled, but they can be interpreted as follows:

- **PC1 (largest variance)** typically captures overall driving *intensity* - drivers with high PC1 scores tend to have higher speeds, higher RPM, and more aggressive acceleration/braking patterns.
- **PC2** typically captures a contrast between different *types* of risky behaviour, e.g. high-throttle / high-RPM driving versus hard-braking / high-z-acceleration driving.
- **Remaining PCs** capture progressively more subtle distributional differences between drivers.

The scatter plot of PC1 vs PC2 (report figure `03_pca_scatter.png`) shows how the six risk tiers separate in this reduced space.  Tiers that are well-separated in PCA space have meaningfully different driving profiles.

> **Important:** PCA is used solely as a *dimensionality reduction preprocessing step*.  The final risk tier assigned to each driver is derived from the **semi-supervised GMM → Ridge model** (see below).  PCA improves numerical stability and reduces noise in the inputs; it does not directly assign or define the tiers.

### 4. Semi-Supervised GMM → Ridge - Risk Tier Assignment

A **semi-supervised** approach combines unsupervised behavioural clustering with supervised claim-amount prediction to assign risk tiers:

1. **Gaussian Mixture Model (GMM)** is fitted on the PCA features of the training policies.  Because GMM is unsupervised, it uses *only* telematics data and never sees claim amounts, so there is no label leakage.  The GMM's hard cluster assignments are one-hot encoded: each policy gets a binary vector with a 1 at its assigned cluster index.

2. **Augmented features:** The one-hot GMM cluster assignments are concatenated with the PCA features to form `X_aug = [PCA | one-hot GMM]` (16 features for k=6).

3. **Ridge regressor** trained on the augmented features predicts log mean claim amount, aligning with the log-link Gamma-GLM used downstream.

4. **Tier boundaries** are learned via 1D K-means on the training-set Ridge predictions, finding natural breakpoints in the risk score distribution rather than forcing equal-sized quantile bins.  Clusters are ordered by ascending centroid so tier 1 always has the lowest predicted risk.

#### Why this model is interpretable

- **16 auditable linear coefficients:** 10 PCA features + 6 GMM probability features, each with a clear sign indicating whether higher values increase or decrease predicted risk.
- **GMM clusters are identifiable driving archetypes:** e.g. "high-speed/high-RPM drivers", "smooth low-speed city drivers" - characterised via radar charts in the report.
- **No hidden layers, trees, or kernel functions:** The full mapping from telematics features to risk tier is fully transparent and auditable.

The semi-supervised GMM → Ridge approach was selected over other candidates (KMeans, GMM-only, Ridge-only, ElasticNet, Ordinal Logit) because it produced the lowest Gamma-GLM **test-set** deviance in model selection (see `report/04_model_selection_deviance.png`).

### 5. Risk Tier Assignment

| Tier | Meaning |
|---|---|
| 1 | Lowest predicted claim amount (safest drivers) |
| 2 | Low risk |
| 3 | Moderate-low risk |
| 4 | Moderate-high risk |
| 5 | High risk |
| 6 | Highest predicted claim amount (riskiest drivers) |

Tier boundaries are learned from the data via 1D K-means, producing naturally sized tiers that reflect the true risk distribution.  The training script verifies that GLM tier coefficients are monotonically non-decreasing (higher tier → higher expected claim) and prints a `✓` confirmation at runtime.

### 6. Gamma-GLM - Loss Cost Prediction

The **driver_risk_tier** is combined with traditional rating factors (policy duration, no-claims discount, vehicle characteristics, driver age and sex) in a **Gamma Generalised Linear Model** with a log link:

```
log(E[claim_amount]) = β₀ + β₁·pol_no_claims_discount + β₂·pol_duration + … + βₖ·driver_risk_tier
```

The Gamma distribution is appropriate for modelling positive, right-skewed claim amounts.  The log link ensures predicted claim amounts are always positive.

Adding the driver risk tier reduces the model's Gamma-GLM deviance, confirming that telematics-derived tiers carry significant predictive information beyond traditional rating factors (see `report/08_deviance_improvement.png`).

> **Deviance interpretation.**  The Gamma deviance is defined as D = 2·Σᵢ[log(ŷᵢ/yᵢ) + (yᵢ − ŷᵢ)/ŷᵢ], where yᵢ is the observed claim amount and ŷᵢ the model's prediction.  It measures lack of fit relative to a saturated model: D = 0 means perfect prediction; higher values indicate more residual unexplained variation.  A reduction in D from baseline to the new model (see Figure 08) means the telematics tier absorbs variation that traditional rating factors could not capture.  Figures 04 and 16 report out-of-fold / held-out deviance so the comparison is not inflated by in-sample overfitting.

---

## Key Model Choices and Justifications

| Decision | Choice | Reason |
|---|---|---|
| Signal encoding | 21-point quantile grid (5% steps) | Captures full distribution shape; 5% steps optimal by test-set deviance (fig 13) |
| Dimensionality reduction | PCA, 10 components | Reduces noise; limits feature-to-observation ratio to ~6 obs/param (105 policies / 17 params); well-conditioned inputs |
| Imputation | KNN (k=5) | Lower test-set deviance than median imputation (fig 14) |
| Risk model | Semi-supervised GMM → Ridge (k=6) | Interpretable, regulatory-compliant; best GLM test-set deviance across all candidates |
| Model-selection objective | GLM test-set deviance (80/20 policy split) | Unbiased estimate: GLM is fit on 80% of LC training policies, evaluated on held-out 20% |
| Number of tiers | 6 | Standard industry practice; balances granularity with data volume |
| GLM family | Gamma with log link | Appropriate for positive right-skewed claim amounts |

---

## Report Figures

| Figure | File | Description |
|---|---|---|
| 1 | `01_pipeline_overview.png` | End-to-end pipeline flow diagram |
| 2 | `02_pca_explained_variance.png` | Cumulative explained variance vs number of PCA components |
| 3 | `03_pca_scatter.png` | Policies plotted in PC1-PC2 space, coloured by risk tier |
| 4 | `04_model_selection_deviance.png` | GLM test-set deviance comparison across all candidate configurations |
| 5 | `05_tier_distribution.png` | Number of policies per risk tier (training set) |
| 6 | `06_claim_by_tier.png` | Claim amount distribution by risk tier (box plots) |
| 7 | `07_glm_coefficients.png` | Forest plot of risk-tier GLM coefficients with confidence intervals |
| 8 | `08_deviance_improvement.png` | Deviance improvement from adding driver risk tier |
| 9 | `09_predicted_vs_actual.png` | Predicted vs actual claim amounts for baseline and new model |
| 10 | `10_tier_driving_profiles_radar.png` | Radar chart of median telematics signals by tier |
| 11 | `11_tier_signal_distributions.png` | Box plots of each telematics signal broken down by tier |
| 12 | `12_quantile_encoding.png` | Illustration of quantile-vector feature encoding |
| 13 | `13_quantile_level_selection.png` | Test-set deviance vs quantile-grid resolution (justifies 5% steps) |
| 14 | `14_imputation_comparison.png` | Median vs KNN imputation comparison |
| 15 | `15_gmm_ridge_tier_assignment.png` | GMM→Ridge semi-supervised predictions → K-means bins → 6 risk tiers |
| 16 | `16_glm_held_out_comparison.png` | Held-out GLM deviance and MAE for each tier assignment method (80-20 split) |

---

## Running the Pipeline

Run all commands from the repository root directory:

```bash
# Install dependencies
pip install -r requirements.txt

# Full end-to-end run (tier assignment → GLM → report)
python run_all.py

# Individual steps
python train.py                     # assign risk tiers, fit GLM, produce test predictions
python generate_report.py           # regenerate all report figures

# Model selection / exploration (not required for production)
python src_model_selection/classify_drivers.py
```

---

## Applying to New (Unseen) Data

On competition day, use `predict.py` to apply the full trained pipeline to new
telematics and loss-cost data:

```bash
# Minimal: new telematics + new test CSV
python predict.py --new-telematics data/new_telematics.parquet \
                  --new-lc-test data/new_LC_test.csv

# Multiple new telematics files
python predict.py --new-telematics data/new_part_1.parquet data/new_part_2.parquet \
                  --new-lc-test data/new_LC_test.csv

# With updated training data
python predict.py --new-telematics data/new_part_1.parquet \
                  --new-lc-test data/new_LC_test.csv \
                  --new-lc-train data/new_LC_train.csv

# Custom output path
python predict.py --new-telematics data/new_telematics.parquet \
                  --new-lc-test data/new_LC_test.csv \
                  --output data/competition_predictions.csv
```

The script will:
1. Load original training data (or replacement if `--new-lc-train` is given)
2. Combine original + new telematics data
3. Re-run feature engineering, PCA, GMM → Ridge tier assignment
4. Fit the Gamma-GLM and produce predictions for the new test policies
5. Save results to `--output` (default: `data/new_predictions.csv`)

---

## Known Limitations

The following limitations are acknowledged for transparency and should be addressed before any production deployment.

### For ML / Data-Science Reviewers

| Limitation | Detail |
|---|---|
| Small sample | Only 105 training policies.  Parameter estimates for the Ridge regressor and Gamma-GLM are unstable at this scale; confidence intervals on tier coefficients are wide.  Results should be interpreted with caution until a larger cohort is available. |
| In-sample evaluation (Fig. 09) | Figure 09 (predicted vs. actual) shows **in-sample fitted values**, not out-of-sample predictions.  The reported *r* values overstate predictive performance.  Out-of-sample model quality should be judged from the test-set deviance scores in Figure 04 and the stratified validation split printed during training. |

### For Insurance Regulators

| Limitation | Detail |
|---|---|
| Gender as a rating factor | `drv_sex1` (biological sex) appears in the GLM formula.  In Ontario, Canada, sex is a permitted actuarial rating factor under the Insurance Act and FSRA guidelines and is retained here.  If the model is deployed outside Ontario (e.g., EU markets post Test-Achats ruling C-236/09, 2012), `drv_sex1` must be removed from the formula. |
| PCA interpretability | The 10 principal components used as model inputs are linear combinations of 190 quantile features and lack direct business meaning.  Regulators may require a plain-language explanation of how each component contributes to the risk tier before approval. |
| Monotonicity of tier coefficients | Tier boundaries are learned from 1D K-means on Ridge predictions and ordered by ascending centroid, ensuring tier 1 has the lowest predicted risk.  The training scripts verify at runtime that GLM tier coefficients are monotonically non-decreasing and print a `✓` confirmation. |
| No out-of-time validation | All evaluation uses cross-validation on a single snapshot of data.  An out-of-time or out-of-geography holdout is required to demonstrate that the model generalises beyond the observed period. |

### For Case-Competition Judges

| Limitation | Detail |
|---|---|
| Tier business case | The choice of 6 tiers is justified by test-set deviance, but the business case (premium differential, adverse selection, customer communication) for exactly 6 tiers rather than 4 or 5 is not quantified here. |
| Claim severity only | The model predicts claim *amount* (severity) but does not model claim *frequency* separately.  A two-part (frequency × severity) model is standard actuarial practice and would be stronger for a competition submission. |

---

## Files

```
├── run_all.py                        # End-to-end runner (train → report)
├── train.py                          # Production training: features → tiers → GLM → predictions
├── predict.py                        # Apply trained pipeline to new/unseen data
├── generate_report.py                # Report figure generation (16 PNGs)
├── pipeline_graphic.py               # Pipeline overview diagram generation
├── fit_loss_cost.py                  # Gamma-GLM fitting utility
├── src/
│   └── data/loaders.py               # Data loading utilities
├── src_model_selection/
│   └── classify_drivers.py           # Exploratory model selection (not used in production)
├── data/
│   ├── dataset_part_{1,2,3}.parquet  # Raw telematics data
│   ├── LC_train.csv                  # Training loss-cost data
│   ├── LC_test.csv                   # Test loss-cost data
│   └── DataDictionary.txt            # Column descriptions
├── report/                           # Generated PNG figures (01-16)
└── Presentation/
    ├── demo.tex                      # LaTeX Beamer slides
    └── sty/                          # Metropolis Beamer theme
```