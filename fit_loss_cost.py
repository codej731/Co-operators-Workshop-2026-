import statsmodels.api as sm
import statsmodels.formula.api as smf

from src.data.loaders import load_train

Loss_Cost_data = load_train()

categorical_cols = [
    "pol_pay_freq",
    "pol_payd",
    "pol_usage",
    "drv_sex1",
    "vh_fuel",
    "vh_type",
]

for col in categorical_cols:
    Loss_Cost_data[col] = Loss_Cost_data[col].astype("category")

formula = """claim_amount ~ pol_no_claims_discount + pol_duration + pol_pay_freq + 
             pol_payd + pol_usage + drv_sex1 + drv_age1 + drv_age_lic2 + 
             vh_fuel + vh_type + vh_speed + vh_value + vh_weight"""

model = smf.glm(
    formula=formula,
    data=Loss_Cost_data,
    family=sm.families.Gamma(link=sm.families.links.Log()),
)

result = model.fit()

print(result.summary())
