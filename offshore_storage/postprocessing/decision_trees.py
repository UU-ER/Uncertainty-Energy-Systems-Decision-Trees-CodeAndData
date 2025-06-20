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
do_preprocessing = 0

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
         "/20241112_Results_h2_market/")
root["em_red"] = Path("//Soliscom.uu.nl/geo/USERS/StaffUsers/6574114/EhubResults"
                    "/StorageOffshore/20241112_Results_h2_market_EmRed/")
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
                            "SummaryStats_" + key)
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
                                                      "tec_combinations")

pred_tec_combs = rf_model_combinations.predict(data_test["x"])
accuracy = accuracy_score(y_test, pred_tec_combs)
print("Accuracy RF model: " + str(accuracy))

# Decision Tree
dt_model_combinations = fit_cost_pruning_tree(x_train, y_train, x_test, y_test,
                                              results_dir,
                                              "tec_combinations",
                                              label_encoder, 0)

plot_fequency_at_node(dt_model_combinations, label_encoder, results_dir, independent_vars)

pred_tec_combs = dt_model_combinations.predict(data_test["x"])
accuracy = accuracy_score(y_test, pred_tec_combs)
print("Accuracy DT model: " + str(accuracy))


# PREDICT EMISSION CASES
x_emred = data_preprocessed["em_red"]["x"]
y_emred = data_preprocessed["em_red"][('tec_combinations', "encoded")]
y_pred = dt_model_combinations.predict(x_emred)
accuracy_em_red = accuracy_score(y_emred, y_pred)

print("Accuracy DT model on emission reduction: " + str(accuracy))

plot_tree(
    dt_model_combinations
)


# SHOW COST MARKUP
cap = pd.DataFrame(data_preprocessed["cap"]["run_info"]["total_npv"])
em_red = pd.DataFrame(data_preprocessed["em_red"]["run_info"]["total_npv"])
demand = pd.DataFrame(data_preprocessed["em_red"]["run_info"]["demand"])
cap.columns = ["cost_cap"]
em_red.columns = ["cost_em_red"]

costs = cap.join(em_red, how="left", validate="1:1")
costs["diff"] = costs["cost_cap"] - costs["cost_em_red"]
costs["diff_perc"] = (costs["cost_cap"] - costs["cost_em_red"])/costs["cost_cap"]
costs.loc[costs["diff_perc"]<=0.01, "diff"] = 0

costs["diff_norm"] = costs["diff"] / costs["cost_cap"].mean()

costs['diff_norm'].hist(bins=100, color='skyblue', edgecolor='black')

costs = costs.join(data_preprocessed["cap"]["x"], how="left", validate="1:1")
costs = costs.join(demand, how="left", validate="1:1")
costs["diff_spec"] = costs["diff"] / costs["demand"]


len(costs[costs["diff_spec"] == 0]) / len(costs["diff_spec"])
len(costs[costs["diff_spec"] <= 5]) / len(costs["diff_spec"])

for target in ['diff_norm', 'diff_perc', 'diff', 'diff_spec']:
    plt.figure()
    fig, axs = plt.subplots(1, 2)
    values = costs[target]

    cut_off = values.mean() + values.std()

    values_larger10 = values[values >= cut_off]
    values = values[values <= cut_off]
    axs[0].hist(values, bins=20, color='blue',
                alpha=1
            )

    axs[1].hist(values_larger10, bins=20, color='blue',
                alpha=1
            )

    plt.savefig(results_dir / ("Hist_Emission_reduction_"+target+".svg"))


dt_model_cost_diff = DecisionTreeRegressor(random_state=0, max_depth=3)
dt_model_cost_diff.fit(costs[data_preprocessed["cap"]["x"].columns], costs['diff_spec'])

text_representation = tree.export_text(dt_model_cost_diff,
                           feature_names=data_preprocessed["cap"]["x"].columns)
print(text_representation)

fig = plt.figure(figsize=(25,20))
tree.plot_tree(dt_model_cost_diff,
                   feature_names=data_preprocessed["cap"]["x"].columns,
                   filled=True)

viz_model = dtreeviz.model(dt_model_cost_diff, np.array(costs[data_preprocessed["cap"]["x"].columns]), np.array(costs['diff_spec']),
                           target_name="target",
                           feature_names=data_preprocessed["cap"]["x"].columns)

v = viz_model.view()
v.save(str(results_dir / Path("DT_cost_diff.svg")))


#
# # 2 PREDICT INDIVIDUAL TECHNOLOGY SELECTION
# rf_model_individual_selection = {}
# dt_model_individual_selection = {}
# for tec in dependent_vars_selection:
#     x_train = data_train["x"]
#     x_test = data_test["x"]
#     y_train = data_train[('tec_selection', tec)]
#     y_train = y_train.replace(0, 'no')
#     y_train = y_train.replace(1, 'yes')
#
#     label_encoder_tec = LabelEncoder()
#     label_encoder_tec.fit(["yes", "no"])
#     y_train = label_encoder_tec.transform(y_train)
#
#     y_test = data_test[('tec_selection', tec)]
#     y_test = y_test.replace(0, 'no')
#     y_test = y_test.replace(1, 'yes')
#     y_test = label_encoder_tec.transform(y_test)
#
#     rf_model_individual_selection[tec]  = determine_feature_importances(x_train,
#                                                       y_train,
#                                                       results_dir,
#                                                       tec)
#
#     dt_model_individual_selection[tec] = fit_cost_pruning_tree(x_train, y_train,
#                                                                x_test,
#                                                            y_test,
#                                                   results_dir,
#                                                   tec,
#                                                   label_encoder_tec)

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
    independent_vars_reg = list(forest_importances[forest_importances <= 0.8].index)
    if len(independent_vars_reg) <= 3:
        # Prevent underfitting
        independent_vars_reg = list(forest_importances.index)[:3]
    if len(independent_vars_reg) >= 8:
        # Prevent overfitting
        independent_vars_reg = list(forest_importances.index)[:3]

    x_train = sm.add_constant(x_train)

    ols_model_individual_sizing[tec] = sm.OLS(y_train, x_train[independent_vars_reg]).fit()
    summary_df = pd.DataFrame({
        "Coefficient": ols_model_individual_sizing[tec].params,
        "Normalized coefficient": ols_model_individual_sizing[tec].params / max(y_train),
        "t-value": ols_model_individual_sizing[tec].tvalues,
        "SD": ols_model_individual_sizing[tec].bse,
        "Normalized SD": ols_model_individual_sizing[tec].bse / max(y_train)
    })
    summary_df.to_excel(results_dir / ("OLS_results" + tec + ".xlsx"))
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



# CHECK PREDICTION
test_predictions = data_test

pred_tec_combs = dt_model_combinations.predict(test_predictions["x"])
pred_tec_combs = label_encoder.inverse_transform(pred_tec_combs)
actual_tec_combs = label_encoder.inverse_transform(data_test[('tec_combinations',
                                                              "encoded")])

fig, ax = plt.subplots(figsize=(10, 10))

disp = ConfusionMatrixDisplay.from_predictions(actual_tec_combs,
                                        pred_tec_combs,
                                        cmap=plt.cm.Blues,
                                       ax=ax)

ax.tick_params(axis='x', labelrotation=90)
fig.tight_layout()
fig.savefig(results_dir / "ConfusionMatrix.svg")


test_predictions[("predictions", "tec_combinations_dt")] = pred_tec_combs

for tec in dependent_vars_selection:
    test_predictions[("predictions", tec)] = 0

for idx, row in test_predictions.iterrows():
    tec_comb = row[("predictions", "tec_combinations_dt")].split(", ")
    tec_comb = [t + "_relevant" for t in tec_comb]
    for t in tec_comb:
        test_predictions.loc[idx, ("predictions", t)] = 1

for tec in dependent_vars_size:
    test_predictions[("predictions", tec)] = ols_model_individual_sizing[
        tec].predict(test_predictions["x"][ols_model_individual_sizing[tec].params.index])

    test_predictions[("predictions", tec)][test_predictions[("predictions", tec)]<=0]\
        = 0

    tec_rel = tec.replace("_size", "")
    tec_rel = tec_rel.replace("hydrogenOffshore", "Electrolyzer_offshore")
    tec_rel = tec_rel.replace("_cap_charge", "")
    tec_rel = tec_rel.replace("_cap_discharge", "")
    tec_rel = tec_rel + "_relevant"

    if tec_rel != "electricityOffshore_relevant":
        size_tec = test_predictions[("predictions", tec_rel)]
        test_predictions.loc[size_tec == 0, ("predictions", tec)] = 0

test_predictions[("predictions", "Battery_cap_charge")][test_predictions[("predictions", "Battery_size")]<=0]\
        = 0
test_predictions[("predictions", "Battery_cap_discharge")][test_predictions[("predictions", "Battery_size")]<=0]\
        = 0
test_predictions[("predictions", "Battery_offshore_cap_charge")][test_predictions[("predictions", "Battery_size")]<=0]\
        = 0
test_predictions[("predictions", "Battery_offshore_cap_discharge")][test_predictions[(
    "predictions", "Battery_offshore_size")]<=0]\
        = 0

for tec in dependent_vars_selection:
    test_predictions[("errors_selection_abs", tec)] = (test_predictions[("predictions",
                                                                   tec)] -
                                          test_predictions[("tec_selection", tec)])

for tec in dependent_vars_size:
    test_predictions[("errors_sizes_abs", tec)] = (test_predictions[("predictions",
                                                                   tec)] -
                                          test_predictions[("tec_size", tec)])

for tec in dependent_vars_size:
    test_predictions[("errors_sizes_rel", tec)] = (test_predictions[("predictions",
                                                                   tec)] -
                                             test_predictions[("tec_size", tec)]) / test_predictions[("tec_size", tec)]


test_predictions.to_excel(results_dir / "Predictions.xlsx")
#
#
#
# # 4 PREDICT TECHNOLOGY SIZES WITH NEURAL NETWORK
# # x = data_cap["x"]
# # x_names = data_cap["x"].columns
# # y = np.array(data_cap["tec_size"])
# # y_names = data_cap["tec_size"].columns
# #
# # x_nn_train, x_nn_test, y_nn_train, y_nn_test = train_test_split(x, y, test_size=0.1,
# #                                                     random_state=42)
# #
# # normalizer = tf.keras.layers.Normalization(axis=-1)
# # normalizer.adapt(np.array(x_nn_train))
# #
# # num_outputs = y.shape[1]
# # num_inputs = x.shape[1]
# #
# # e = {}
# # for u in [4, 8, 16, 32, 64, 128]:
# #     model = keras.Sequential([
# #         # Normalization layer
# #         normalizer,
# #
# #         # Input layer and hidden layers
# #         tf.keras.layers.Dense(u, activation='relu'),
# #         tf.keras.layers.Dense(int(u/2), activation='relu'),
# #         tf.keras.layers.Dense(int(u/2), activation='relu'),
# #         tf.keras.layers.Dense(int(u/2), activation='relu'),
# #
# #         # Output layer
# #         tf.keras.layers.Dense(num_outputs, activation='linear')
# #
# #     ])
# #
# #     model.compile(loss='mean_absolute_error',
# #                   optimizer=tf.keras.optimizers.Adam(0.001))
# #
# #
# #     model.summary()
# #
# #     history = model.fit(
# #         x_nn_train,
# #         y_nn_train,
# #         validation_split=0.1,
# #         verbose=0, epochs=100)
# #
# #     y_hat = model.predict(x_nn_test)
# #     y_hat = pd.DataFrame(y_hat, columns=y_names)
# #     y_actual = pd.DataFrame(y_nn_test, columns=y_names)
# #
# #     errors = abs(y_hat - y_actual)
# #     e[u] = errors.sum().sum()
#
#
#
#
#
#
#
#
#
#
#
#
