import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.model_selection import train_test_split

from src.data.loaders import load_test, load_train


def run_model():
    Loss_Cost_data = load_train()

    categorical_cols = [
        "pol_pay_freq",
        "pol_payd",
        "pol_usage",
        "drv_sex1",
        "drv_drv2",
        "vh_fuel",
        "vh_type",
        "driver_risk_tier",
    ]

    for col in categorical_cols:
        Loss_Cost_data[col] = Loss_Cost_data[col].astype("category")

    formula = """claim_amount ~ pol_no_claims_discount + pol_pay_freq + 
                 pol_payd + pol_usage + drv_sex1 + drv_age1 + drv_age_lic2 + 
                 drv_drv2 + vh_fuel + vh_type + vh_speed + vh_value + vh_weight + driver_risk_tier"""

    # NOTE: drv_sex1 (biological sex) is included in the formula above.  In
    # Ontario, Canada, sex is a permitted actuarial rating factor under the
    # Insurance Act and FSRA guidelines, so this variable may be retained for
    # Ontario-based deployment.  If the model is later deployed in jurisdictions
    # where sex-based pricing is restricted (e.g., EU post Test-Achats ruling,
    # C-236/09, 2012), drv_sex1 must be removed from the formula.

    # ------------------------------------------------------------------
    # Stratified 90-10 train-validation split for model validation.
    # Stratify by driver_risk_tier to preserve tier proportions in both
    # the training and validation subsets.  Cross-validation was already
    # performed during model selection, so a single large split is
    # sufficient here.
    # ------------------------------------------------------------------
    glm_train, glm_val = train_test_split(
        Loss_Cost_data,
        test_size=0.10,
        random_state=42,
        stratify=Loss_Cost_data["driver_risk_tier"],
    )

    val_model = smf.glm(
        formula=formula,
        data=glm_train,
        family=sm.families.Gamma(link=sm.families.links.Log()),
        offset=np.log(glm_train["pol_duration"]),
    )
    val_result = val_model.fit()

    val_preds = val_result.predict(glm_val, offset=np.log(glm_val["pol_duration"]))
    val_actuals = glm_val["claim_amount"].values
    val_mae = np.mean(np.abs(val_actuals - val_preds))
    # Gamma deviance: 2 * sum(log(y_pred/y_true) + (y_true - y_pred)/y_pred)
    # Guard against non-positive values (Gamma GLM requires strictly positive
    # actuals; Log link guarantees positive predictions).
    valid = (val_actuals > 0) & (val_preds > 0)
    val_deviance = 2.0 * np.sum(
        np.log(val_preds[valid] / val_actuals[valid])
        + (val_actuals[valid] - val_preds[valid]) / val_preds[valid]
    )
    print("\n--- Validation split results (90-10, stratified by driver_risk_tier) ---")
    print(f"  Validation set size : {len(glm_val)}")
    n_valid = int(valid.sum())
    print(
        f"  Gamma deviance      : {val_deviance:.4f}  ({val_deviance / n_valid:.4f} per obs, n={n_valid})"
    )
    print(f"  MAE                 : {val_mae:.4f}")
    print("------------------------------------------------------------------------\n")

    # ------------------------------------------------------------------
    # Final model: fit on the full LC_train data for test-set predictions.
    # ------------------------------------------------------------------
    model = smf.glm(
        formula=formula,
        data=Loss_Cost_data,
        family=sm.families.Gamma(link=sm.families.links.Log()),
        offset=np.log(Loss_Cost_data["pol_duration"]),
    )

    result = model.fit()

    print(result.summary())

    # ------------------------------------------------------------------
    # Regulatory / actuarial sanity check: tier coefficients should be
    # monotonically non-decreasing (higher tier → higher log-claim).
    # ------------------------------------------------------------------
    summary_df = result.summary2().tables[1]
    tier_rows = summary_df[summary_df.index.str.startswith("driver_risk_tier")]
    tier_coefs = tier_rows["Coef."].sort_index()
    if len(tier_coefs) > 1:
        if not all(
            tier_coefs.iloc[i] <= tier_coefs.iloc[i + 1]
            for i in range(len(tier_coefs) - 1)
        ):
            print(
                "\n⚠  WARNING: driver_risk_tier GLM coefficients are NOT "
                "monotonically non-decreasing.  Review tier boundaries.\n"
                f"  Tier coefficients: {tier_coefs.to_dict()}\n"
            )
        else:
            print("\n✓  Tier coefficients are monotonically non-decreasing.\n")

    # Produce predictions on the test set
    LC_test_data = load_test()
    for col in categorical_cols:
        if col in LC_test_data.columns:
            LC_test_data[col] = LC_test_data[col].astype("category")

    LC_test_data["predicted_claim_amount"] = result.predict(
        LC_test_data, offset=np.log(LC_test_data["pol_duration"])
    )
    LC_test_data[["PolicyID", "predicted_claim_amount"]].rename(
        columns={"predicted_claim_amount": "claim_amount"}
    ).to_csv("data/LC_test_predictions.csv", index=False)
    print("\nTest-set predictions saved to data/LC_test_predictions.csv")


if __name__ == "__main__":
    run_model()
