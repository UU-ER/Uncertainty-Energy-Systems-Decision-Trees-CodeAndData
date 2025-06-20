from pathlib import Path
import pandas as pd
import statsmodels.api as sm

from offshore_storage.postprocessing.utilities import (preprocessing, rename_vars)


do_preprocessing = 0

root = Path("//Soliscom.uu.nl/geo/USERS/StaffUsers/6574114/EhubResults/StorageOffshore"
         "/20241112_Results_h2_market/")
results_dir = Path("C:/Users/6574114/OneDrive - Universiteit Utrecht/Offshore "
                   "Storage_Full Paper/Results/all_cys/20241112")

dependent_vars_selection = ["Battery_installed", "Electrolyzer_offshore_installed",
       "Battery_offshore_installed", "H2_Cavern_installed",
       "Electrolyzer_installed", "FuelCell_installed"]

independent_vars = ["ss", "os", "d", "conv_cost", "conv_cap", "value_h2",
                    "size_h2_market","h2_intake", "cy",
           "on_offshore_connection",
           "Storage_Battery-unit_capex", "Storage_Battery-capex_charging_power",
           "Electrolyzer_offshore-unit_capex",
           "Storage_Battery_offshore-unit_capex",
           "Storage_Battery_offshore-capex_charging_power",
           "Storage_H2_Cavern-unit_capex",
           "Storage_H2_Cavern-capex_charging_power", "Electrolyzer-unit_capex",
           "FuelCell-unit_capex", "electricityOffshore-gamma",
           "hydrogenOffshore-gamma"]

dependent_vars_size = ["hydrogenOffshore", "electricityOffshore",
                       "Storage_H2_Cavern_size", "Storage_Battery_offshore_size",
                       "Storage_Battery_size",
                       "FuelCell_size", "Electrolyzer_offshore_size",
                       "Electrolyzer_size", "Storage_H2_Cavern_cap_charge",
                       "Storage_Battery_offshore_cap_charge",
                       "Storage_Battery_cap_charge",
                       "Storage_H2_Cavern_cap_discharge",
                       "Storage_Battery_offshore_cap_discharge",
                       "Storage_Battery_cap_discharge"]

dir = root / "Summary_processed_with_operational_KPIs.xlsx"
# dir = root / "Summary_processed.xlsx"

if do_preprocessing:
    data_preprocessed = preprocessing(dir, independent_vars, dependent_vars_selection, dependent_vars_size)
    data_preprocessed.to_excel(root / "Summary_recoded_with_operational_KPIs_withoph.xlsx")

else:
    data_preprocessed = pd.read_excel(root / "Summary_recoded_with_operational_KPIs_withoph.xlsx",
                                           header=[0, 1],
                                           index_col=0)

# Rename vars
independent_vars = rename_vars(independent_vars)
dependent_vars_selection = rename_vars(dependent_vars_selection)
dependent_vars_size = rename_vars(dependent_vars_size)
dependent_vars_selection = [i.replace("_installed", "_relevant") for i in
                            dependent_vars_selection]
tecs = [col.replace('_relevant', '') for col in dependent_vars_selection]


cf = {}
sd = {}
su = {}
min_cf = {}
max_cf = {}
sd_cf = {}
cycles = {}
cf_highlow = {}
correlations = {}
operating_hours = {}


for tec in ['Electrolyzer', 'Electrolyzer_offshore', 'FuelCell']:
    tec_selected = data_preprocessed[('tec_size', tec + "_size")] > 0.1


    sd[tec] = data_preprocessed[('su', tec + "_su")][tec_selected].mean()
    su[tec] = data_preprocessed[('sd', tec + "_sd")][tec_selected].mean()

    cf_profile = data_preprocessed[('cf', tec + "_cf")][tec_selected]
    cf[tec] = cf_profile.mean()
    min_cf[tec] = cf_profile.min()
    max_cf[tec] = cf_profile.max()
    sd_cf[tec] = cf_profile.std()

    quantiles = cf_profile.quantile([.25, .5, .75])
    quantile_25 = quantiles[0.25]
    quantile_75 = quantiles[0.75]

    data_low_cf = data_preprocessed[data_preprocessed[('cf', tec + "_cf")] <= quantile_25]
    data_high_cf = data_preprocessed[data_preprocessed[('cf', tec + "_cf")] >= quantile_75]

    independent_xs = data_preprocessed["x"][tec_selected]
    y = cf_profile

    results = {}

    for col in independent_xs:
        if not col.startswith("Cy"):
            x = sm.add_constant(independent_xs[col])
            model = sm.OLS(y, x)
            results_ols = model.fit()
            coef = results_ols.params[1]  # Coefficient (slope)
            r_squared = results_ols.rsquared
            results[col] = {"coefficient": coef, "R2": r_squared}

    correlations[tec] = pd.DataFrame(results).T

    cf_highlow[tec] = pd.DataFrame(
        {
            "mean total": data_preprocessed["x"][tec_selected].mean(),
            "mean low cf": data_low_cf["x"].mean(),
            "mean high cf":  data_high_cf["x"].mean(),
            "normalized low cf":  (data_low_cf["x"].mean() -  data_preprocessed["x"].mean()) / data_preprocessed["x"].mean(),
            "normalized high cf":  (data_high_cf["x"].mean() -  data_preprocessed["x"].mean()) / data_preprocessed["x"].mean(),
        })


for tec in ['Battery_offshore', 'Battery', 'H2_Cavern']:
    tec_selected = data_preprocessed[('tec_size', tec + "_size")] > 0.1

    c = data_preprocessed[('cf', tec + "_discharging_cf")] * 8760 * data_preprocessed[('tec_size', tec + "_cap_discharge")] / data_preprocessed[('tec_size', tec + "_size")]
    cycles[tec + "_cycles"] = c.mean()

    operating_hours[tec + "_charging_oph"] = data_preprocessed[('oph', tec + "_oph_charge")][tec_selected].mean()
    sd[tec + "_charging"] = data_preprocessed[('su', tec + "_charging_su")][tec_selected].mean()
    su[tec + "_charging"] = data_preprocessed[('sd', tec + "_charging_sd")][tec_selected].mean()

    operating_hours[tec + "_discharging_oph"] = data_preprocessed[('oph', tec + "_oph_discharge")][tec_selected].mean()
    sd[tec + "_discharging"] = data_preprocessed[('su', tec + "_discharging_su")][tec_selected].mean()
    su[tec + "_discharging"] = data_preprocessed[('sd', tec + "_discharging_sd")][tec_selected].mean()

    # cf_profile = data_preprocessed[('cf', tec + "_charging_cf")][tec_selected]
    # cf[tec] = cf_profile.mean()
    # min_cf[tec] = cf_profile.min()
    # max_cf[tec] = cf_profile.max()
    # sd_cf[tec] = cf_profile.std()

    quantiles = c.quantile([.25, .5, .75])
    quantile_25 = quantiles[0.25]
    quantile_75 = quantiles[0.75]

    data_low_cf = data_preprocessed[c <= quantile_25]
    data_high_cf = data_preprocessed[c >= quantile_75]

    independent_xs = data_preprocessed["x"][tec_selected]
    y = c[tec_selected]

    results = {}

    for col in independent_xs:
        if not col.startswith("Cy"):
            print(x)
            x = sm.add_constant(independent_xs[col])
            model = sm.OLS(y, x)
            results_ols = model.fit()
            coef = results_ols.params[1]  # Coefficient (slope)
            r_squared = results_ols.rsquared
            results[col] = {"coefficient": coef, "R2": r_squared}

    correlations[tec] = pd.DataFrame(results).T

    cf_highlow[tec] = pd.DataFrame(
        {
            "mean total": data_preprocessed["x"][tec_selected].mean(),
            "mean low cf": data_low_cf["x"].mean(),
            "mean high cf":  data_high_cf["x"].mean(),
            "normalized low cf":  (data_low_cf["x"].mean() -  data_preprocessed["x"].mean()) / data_preprocessed["x"].mean(),
            "normalized high cf":  (data_high_cf["x"].mean() -  data_preprocessed["x"].mean()) / data_preprocessed["x"].mean(),
        })


tec = 'Electrolyzer_offshore'
tec_selected = data_preprocessed[('tec_size', tec + "_size")] > 0.1
subset = data_preprocessed[:][tec_selected]
summary = subset.groupby(["on_offshore_connection"]).mean(numeric_only=True)
summary[tec + "_cf"]

tec = 'Battery_offshore'
tec_selected = data_preprocessed[('tec_size', tec + "_size")] > 0.1
subset = data_preprocessed[:][tec_selected]
summary = subset.groupby(["on_offshore_connection"]).mean(numeric_only=True)
summary[tec + "_discharging_cf"]

# Create DataFrame with MultiIndex
operation_df = pd.DataFrame({'cf': cf, 'min_cf': min_cf, 'max_cf': max_cf, 'sd_cf': sd_cf, 'sd': sd, 'su': su, 'cycles': cycles, 'oph': operating_hours})

# Transpose to have technologies as index and cf/sd/su as columns
operation_df = operation_df.T

operation_df.to_excel(results_dir/"TechnologyOperation.xlsx")

# Define the output Excel file name
output_file = results_dir/"TechnologyOperation_detailed_cf.xlsx"

# Write to Excel with multiple sheets
with pd.ExcelWriter(output_file, engine="xlsxwriter") as writer:
    for sheet_name, df in cf_highlow.items():
        df.to_excel(writer, sheet_name=sheet_name, index=True)

#
output_file = results_dir/"TechnologyOperation_correlcation_ols.xlsx"

# Write to Excel with multiple sheets
with pd.ExcelWriter(output_file, engine="xlsxwriter") as writer:
    for sheet_name, df in correlations.items():
        df.to_excel(writer, sheet_name=sheet_name, index=True)

