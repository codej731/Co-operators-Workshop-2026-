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
Ridge Regressor  →  Tier Assignment (6 tiers)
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

### 2. Feature Engineering – Quantile-Vector Encoding

Rather than summarising each signal with a single statistic (e.g. mean speed), the **entire distribution** of each signal is captured per driver using a 21-point quantile grid: 0%, 5%, 10%, …, 100%.  This gives 21 features per signal × 8 signals + 1 trip-count feature = **169 features per driver**.

**Why quantiles?**  A single mean value cannot distinguish, for example, a driver who occasionally drives very fast from one who drives at a consistently moderate speed.  The full quantile vector preserves the shape of the distribution, allowing the model to identify risky tail behaviour.

### 3. Dimensionality Reduction – PCA

The 169-dimensional quantile feature matrix is standardised (zero mean, unit variance) and reduced to **30 principal components (PCs)** using Principal Component Analysis (PCA).

**Interpreting the PCA components for regulators:**

PCA finds linear combinations of the original 169 quantile features that capture the most variance across drivers.  The components are not individually labelled, but they can be interpreted as follows:

- **PC1 (largest variance)** typically captures overall driving *intensity* – drivers with high PC1 scores tend to have higher speeds, higher RPM, and more aggressive acceleration/braking patterns.
- **PC2** typically captures a contrast between different *types* of risky behaviour, e.g. high-throttle / high-RPM driving versus hard-braking / high-z-acceleration driving.
- **Remaining PCs** capture progressively more subtle distributional differences between drivers.

The scatter plot of PC1 vs PC2 (report figure `03_pca_scatter.png`) shows how the six risk tiers separate in this reduced space.  Tiers that are well-separated in PCA space have meaningfully different driving profiles.

> **Important:** PCA is used solely as a *dimensionality reduction preprocessing step*.  The final risk tier assigned to each driver is derived from the **Ridge Regressor's predicted claim amount** (see below).  Because the Ridge Regressor is trained on the PCA features, PCA indirectly influences the tier assignment – it determines the input representation that the regressor uses to predict claim amounts.  PCA improves numerical stability and reduces noise in those inputs; it does not directly assign or define the tiers.

### 4. Ridge Regressor – Continuous Risk Scoring

A **Ridge Regression** model is trained on the PCA features to predict each driver's **log mean claim amount** from historical loss-cost data.  Ridge regression is a linear model with L2 regularisation (penalty on coefficient magnitude), which prevents overfitting and produces stable, interpretable predictions.  Predicting on the log scale aligns with the log-link Gamma-GLM used downstream and gives a more symmetric, better-conditioned regression target.

- **Target variable:** log of mean historical claim amount per policy (continuous)
- **Regularisation:** α = 1.0 (controls the trade-off between fit and coefficient shrinkage)
- **Cross-validation:** RepeatedKFold (5 folds × 3 repeats) is used during model selection to ensure out-of-fold (OOF) deviance scores are unbiased

Ridge was selected over other candidates (KMeans clustering, Gaussian Mixture Models, GradientBoostingClassifier, semi-supervised GMM + Ridge) because it produced the lowest Gamma-GLM deviance in cross-validation (see `report/04_model_selection_deviance.png`).

**Why Ridge and not a more complex model?**  Insurance regulators require models to be interpretable.  Ridge regression provides a linear, auditable mapping from driving behaviour (PCA features) to predicted claim cost, with no black-box components.

### 5. Quantile Binning – Risk Tiers

The Ridge Regressor's continuous predicted claim-amount scores are divided into **six equal-sized quantile bins** using the training-set predictions.  The bin boundaries are derived from the training data and applied consistently to both training and test policies.

| Tier | Meaning |
|---|---|
| 1 | Lowest predicted claim amount (safest drivers) |
| 2 | Low risk |
| 3 | Moderate-low risk |
| 4 | Moderate-high risk |
| 5 | High risk |
| 6 | Highest predicted claim amount (riskiest drivers) |

Each tier contains approximately equal numbers of training policies (exactly 1/6 of the training set, with slight variation due to rounding when the total is not divisible by 6), giving balanced groups.

### 6. Gamma-GLM – Loss Cost Prediction

The **driver_risk_tier** is combined with traditional rating factors (policy duration, no-claims discount, vehicle characteristics, driver age and sex) in a **Gamma Generalised Linear Model** with a log link:

```
log(E[claim_amount]) = β₀ + β₁·pol_no_claims_discount + β₂·pol_duration + … + βₖ·driver_risk_tier
```

The Gamma distribution is appropriate for modelling positive, right-skewed claim amounts.  The log link ensures predicted claim amounts are always positive.

Adding the driver risk tier reduces the model's Gamma-GLM deviance (a measure of lack of fit; lower is better), confirming that telematics-derived tiers carry significant predictive information beyond traditional rating factors (see `report/08_deviance_improvement.png`).

---

## Key Model Choices and Justifications

| Decision | Choice | Reason |
|---|---|---|
| Signal encoding | 21-point quantile grid (5% steps) | Captures full distribution shape; 5% steps optimal by OOF deviance (fig 13) |
| Dimensionality reduction | PCA, 30 components | Retains >98% variance; reduces noise; improves Ridge stability |
| Imputation | KNN (k=5) | Lower OOF deviance than median imputation (fig 14) |
| Risk model | Ridge Regressor | Linear, interpretable, regulatory-compliant; best OOF deviance |
| Number of tiers | 6 | Standard industry practice; balances granularity with data volume |
| GLM family | Gamma with log link | Appropriate for positive right-skewed claim amounts |

---

## Report Figures

| Figure | File | Description |
|---|---|---|
| 1 | `01_pipeline_overview.png` | End-to-end pipeline flow diagram |
| 2 | `02_pca_explained_variance.png` | Cumulative explained variance vs number of PCA components |
| 3 | `03_pca_scatter.png` | Policies plotted in PC1–PC2 space, coloured by risk tier |
| 4 | `04_model_selection_deviance.png` | GLM deviance comparison across all 15 candidate configurations |
| 5 | `05_tier_distribution.png` | Number of policies per risk tier (training set) |
| 6 | `06_claim_by_tier.png` | Claim amount distribution by risk tier (box plots) |
| 7 | `07_glm_coefficients.png` | Forest plot of risk-tier GLM coefficients with confidence intervals |
| 8 | `08_deviance_improvement.png` | Deviance improvement from adding driver risk tier |
| 9 | `09_predicted_vs_actual.png` | Predicted vs actual claim amounts for baseline and new model |
| 10 | `10_tier_driving_profiles_radar.png` | Radar chart of median telematics signals by tier |
| 11 | `11_tier_signal_distributions.png` | Box plots of each telematics signal broken down by tier |
| 12 | `12_quantile_encoding.png` | Illustration of quantile-vector feature encoding |
| 13 | `13_quantile_level_selection.png` | OOF deviance vs quantile-grid resolution (justifies 5% steps) |
| 14 | `14_imputation_comparison.png` | Median vs KNN imputation comparison |
| 15 | `15_ridge_tier_assignment.png` | Ridge scores sorted and binned into six risk tiers |

---

## Running the Pipeline

Run all commands from the repository root directory (`Cooperators2026_copilot_again/`):

```bash
# Full end-to-end run (classification → GLM → report)
python run_all.py

# Individual steps
python classify_drivers.py          # assign driver_risk_tier to LC CSVs
python fit_loss_cost.py             # fit GLM and produce test predictions
python generate_report.py           # regenerate all report figures
```

---

## Known Limitations

The following limitations are acknowledged for transparency and should be addressed before any production deployment.

### For ML / Data-Science Reviewers

| Limitation | Detail |
|---|---|
| Small sample | Only 105 training policies.  Parameter estimates for the Ridge regressor and Gamma-GLM are unstable at this scale; confidence intervals on tier coefficients are wide.  Results should be interpreted with caution until a larger cohort is available. |
| In-sample evaluation (Fig. 09) | Figure 09 (predicted vs. actual) shows **in-sample fitted values**, not out-of-sample predictions.  The reported *r* values overstate predictive performance.  Out-of-sample model quality should be judged from the OOF deviance scores in Figure 04 and the stratified validation split printed during training. |
| Preprocessing data leakage (fixed) | Previous versions fitted the StandardScaler and PCA on all policies (train + test combined).  This has been corrected: the scaler and PCA are now fitted exclusively on training policies and then applied to all policies. |

### For Insurance Regulators

| Limitation | Detail |
|---|---|
| Gender as a rating factor | `drv_sex1` (biological sex) appears in the GLM formula.  In Ontario, Canada, sex is a permitted actuarial rating factor under the Insurance Act and FSRA guidelines and is retained here.  If the model is deployed outside Ontario (e.g., EU markets post Test-Achats ruling C-236/09, 2012), `drv_sex1` must be removed from the formula. |
| PCA interpretability | The 30 principal components used as Ridge inputs are linear combinations of 169 quantile features and lack direct business meaning.  Regulators may require a plain-language explanation of how each component contributes to the risk tier before approval. |
| Monotonicity of tier coefficients | After the initial Ridge quantile-binning step, tier labels are re-ordered by observed mean claim amount in the training set so that tier 1 always has the lowest mean and tier 6 the highest.  This ensures GLM tier coefficients are monotonically non-decreasing, which is required for actuarial coherence.  The training scripts verify this at runtime and print a `✓` confirmation. |
| No out-of-time validation | All evaluation uses cross-validation on a single snapshot of data.  An out-of-time or out-of-geography holdout is required to demonstrate that the model generalises beyond the observed period. |

### For Case-Competition Judges

| Limitation | Detail |
|---|---|
| Tier business case | The choice of 6 tiers is justified by OOF deviance, but the business case (premium differential, adverse selection, customer communication) for exactly 6 tiers rather than 4 or 5 is not quantified here. |
| Claim severity only | The model predicts claim *amount* (severity) but does not model claim *frequency* separately.  A two-part (frequency × severity) model is standard actuarial practice and would be stronger for a competition submission. |

---

## Files

```
├── classify_drivers.py             # Production classification pipeline
├── fit_loss_cost.py                # Gamma-GLM fit and prediction
├── generate_report.py              # Report figure generation
├── train.py                        # Standalone training script
├── run_all.py                      # End-to-end runner
├── pipeline_graphic.py             # Pipeline overview graphics
├── src/
│   └── data/loaders.py             # Data loading utilities
├── src_model_selection/
│   └── classify_drivers.py         # Exploratory model selection
├── data/
│   ├── LC_train.csv                # Training loss-cost data (with risk tiers)
│   ├── LC_test.csv                 # Test loss-cost data (with risk tiers)
│   └── LC_test_predictions.csv     # Test-set predicted claim amounts
└── report/                         # Generated PNG figures (01–15)
```
