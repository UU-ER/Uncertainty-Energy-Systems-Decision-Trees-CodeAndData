import pandas as pd
import numpy as np
from pathlib import  Path
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import statsmodels.api as sm
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import dtreeviz
from sklearn.tree import plot_tree
from sklearn import tree
from sklearn.metrics import ConfusionMatrixDisplay

from offshore_storage.postprocessing.utilities import (write_summary_stats,
                                                       determine_feature_importances,
                                                       rename_vars,
                                                       fit_cost_pruning_tree,
                                                       preprocessing,
                                                       plot_fequency_at_node)

# SETTINGS
do_preprocessing = 1

dependent_vars_selection = ["Battery_installed", "Electrolyzer_offshore_installed",
       "Battery_offshore_installed", "H2_Cavern_installed",
       "Electrolyzer_installed", "FuelCell_installed"]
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

# Path & Load data
root = {}
root["cap"] = Path("//Soliscom.uu.nl/geo/USERS/StaffUsers/6574114/EhubResults/StorageOffshore"
         "/20241112_Results_h2_market_FC_Cavern/")
results_dir = Path("C:/Users/6574114/OneDrive - Universiteit Utrecht/Offshore "
                   "Storage_Full Paper/Results/all_cys/20241112")
dir = {}
for key in root:
    dir[key] = root[key] / "Summary_processed.xlsx"

# Prepare/get data
data_preprocessed = {}
for key in root:
    if do_preprocessing:
        data_preprocessed[key] = preprocessing(dir[key], independent_vars, dependent_vars_selection, dependent_vars_size)
        data_preprocessed[key].to_excel(root[key]/ "Summary_recoded.xlsx")
        write_summary_stats(data_preprocessed[key]["tec_selection"], results_dir,
                            "SummaryStats_Cavern_FC" + key)
    else:
        data_preprocessed[key] = pd.read_excel(root[key] / "Summary_recoded.xlsx",
                                          header=[0,1],
                                          index_col=0)

# Rename vars
independent_vars = rename_vars(independent_vars)
dependent_vars_selection = rename_vars(dependent_vars_selection)
dependent_vars_size = rename_vars(dependent_vars_size)
dependent_vars_selection = [i.replace("_installed", "_relevant") for i in
                            dependent_vars_selection]

# Encode combinations
label_encoder = LabelEncoder()
all_possible_combinations = pd.concat([data_preprocessed[key] for key in data_preprocessed])
label_encoder.fit(all_possible_combinations[('tec_combinations', "label")])
for key in root:
    data_preprocessed[key][('tec_combinations', "encoded")] = label_encoder.transform(data_preprocessed[key][('tec_combinations', "label")])

# Split set
(data_train, data_test) = train_test_split(data_preprocessed["cap"],
                                                      test_size=0.1,
                                                      random_state=42)


# 1 DECISION TREE FOR TECHNOLOGY COMBINATIONS SELECTION
x_train = data_train["x"]
x_test = data_test["x"]
y_train = data_train[('tec_combinations', "encoded")]
y_test = data_test[('tec_combinations', "encoded")]

# Random Forest
rf_model_combinations = determine_feature_importances(x_train,
                                                      y_train,
                                                      results_dir,
                                                      "tec_combinations_FC_cavern")

pred_tec_combs = rf_model_combinations.predict(data_test["x"])
accuracy = accuracy_score(y_test, pred_tec_combs)
print("Accuracy RF model: " + str(accuracy))

# Decision Tree
dt_model_combinations = fit_cost_pruning_tree(x_train, y_train, x_test, y_test,
                                              results_dir,
                                              "tec_combinations_FC_cavern",
                                              label_encoder, 0)

pred_tec_combs = dt_model_combinations.predict(data_test["x"])
accuracy = accuracy_score(y_test, pred_tec_combs)
print("Accuracy DT model: " + str(accuracy))


# 3 PREDICT TECHNOLOGY SIZES
rf_model_individual_sizing = {}
ols_model_individual_sizing = {}
for tec in dependent_vars_size:
    tec_selected_train = data_train[('tec_size', tec)] > 0.1
    tec_selected_test = data_test[('tec_size', tec)] > 0.1

    # x_train = data_train["x"][tec_selected_train]
    x_train = data_train["x"]
    x_train = x_train.loc[tec_selected_train, ~data_train["x"].columns.str.startswith(
        'Cy_')]
    y_train = data_train[('tec_size', tec)][tec_selected_train]
    # y_test = data_test[('tec_size', tec)][tec_selected_test]

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(x_train, y_train)
    rf_model_individual_sizing[tec] = rf

    importances = rf.feature_importances_
    forest_importances = pd.Series(importances, index=x_train.columns).sort_values(
        ascending=False).cumsum()

    independent_vars_reg = list(forest_importances.index)[:3]

    # independent_vars_reg = list(forest_importances[forest_importances <= 0.8].index)
    # if len(independent_vars_reg) <= 3:
    #     # Prevent underfitting
    #     independent_vars_reg = list(forest_importances.index)[:3]
    # if len(independent_vars_reg) >= 8:
    #     # Prevent overfitting
    #     independent_vars_reg = list(forest_importances.index)[:3]

    x_train = sm.add_constant(x_train)

    ols_model_individual_sizing[tec] = sm.OLS(y_train, x_train[independent_vars_reg]).fit()
    summary_df = pd.DataFrame({
        "Coefficient": ols_model_individual_sizing[tec].params,
        "Normalized coefficient": ols_model_individual_sizing[tec].params / max(y_train),
        "t-value": ols_model_individual_sizing[tec].tvalues,
        "SD": ols_model_individual_sizing[tec].bse,
        "Normalized SD": ols_model_individual_sizing[tec].bse / max(y_train)
    })
    summary_df.to_excel(results_dir / ("cavern_fuel_cell_OLS_results_" + tec + ".xlsx"))
    print(tec)
    #
    # if tec in ["H2_Cavern_size", "FuelCell_size", "H2_Cavern_cap_charge",
    #                "H2_Cavern_cap_discharge"]:
    #     print(tec)
    #     summary_dct = {}
    #     for par in x_train:
    #         if par != "const":
    #             x = x_train[par]
    #             x = sm.add_constant(x)
    #
    #             y = y_train
    #             ols_model = sm.OLS(y, x).fit()
    #
    #             summary_dct[par] = {
    #                 "Coefficient": ols_model.params[1],
    #                 "Normalized coefficient": ols_model.params[1] / max(y),
    #                 "t-value": ols_model.tvalues[1],
    #                 "R2": ols_model.rsquared
    #             }
    #     summary_df = pd.DataFrame(summary_dct).T
    #     summary_df = summary_df.sort_values(by=["R2"])
    #     summary_df.to_excel(results_dir / ("OLS_results" + tec + ".xlsx"))
    print(summary_df)

