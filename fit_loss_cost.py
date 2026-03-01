import statsmodels.api as sm
import statsmodels.formula.api as smf

from src.data.loaders import load_test, load_train


def run_model():
    Loss_Cost_data = load_train()

    categorical_cols = [
        "pol_pay_freq",
        "pol_payd",
        "pol_usage",
        "drv_sex1",
        "vh_fuel",
        "vh_type",
        "driver_risk_tier",
    ]

    for col in categorical_cols:
        Loss_Cost_data[col] = Loss_Cost_data[col].astype("category")

    formula = """claim_amount ~ pol_no_claims_discount + pol_duration + pol_pay_freq + 
                 pol_payd + pol_usage + drv_sex1 + drv_age1 + drv_age_lic2 + 
                 vh_fuel + vh_type + vh_speed + vh_value + vh_weight + driver_risk_tier"""

    model = smf.glm(
        formula=formula,
        data=Loss_Cost_data,
        family=sm.families.Gamma(link=sm.families.links.Log()),
    )

    result = model.fit()

    print(result.summary())

    # Produce predictions on the test set
    LC_test_data = load_test()
    for col in categorical_cols:
        if col in LC_test_data.columns:
            LC_test_data[col] = LC_test_data[col].astype("category")

    LC_test_data["predicted_claim_amount"] = result.predict(LC_test_data)
    LC_test_data[["PolicyID", "predicted_claim_amount"]].rename(
        columns={"predicted_claim_amount": "claim_amount"}
    ).to_csv("data/LC_test_predictions.csv", index=False)
    print("\nTest-set predictions saved to data/LC_test_predictions.csv")


if __name__ == "__main__":
    run_model()

