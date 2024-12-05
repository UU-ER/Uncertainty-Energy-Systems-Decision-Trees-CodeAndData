import dtreeviz
import pandas as pd
from pathlib import  Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import statsmodels.api as sm
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.tree import plot_tree
from mpl_toolkits.axes_grid1 import Divider, Size
from sklearn.metrics import accuracy_score

from offshore_storage.postprocessing.utilities import (get_relevant_cases, \
    write_summary_stats, determine_feature_importances, rename_columns, rename_vars,
                                                       fit_cost_pruning_tree)

# SETTINGS
threshold = 0.01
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
root = Path("//ad.geo.uu.nl/Users/StaffUsers/6574114/EhubResults/StorageOffshore"
         "/20241112_Results_h2_market/")
results_dir = Path("C:/Users/6574114/OneDrive - Universiteit Utrecht/Offshore "
                   "Storage_Full Paper/Results/all_cys/20241112")
dir = root / "Summary_processed.xlsx"

if do_preprocessing:
    data = pd.read_excel(dir, index_col=0)

    # Filter data
    data = data[data["solver_status"] =="optimal"]

    # Preprocess data
    data = rename_columns(data)
    independent_vars = rename_vars(independent_vars)
    dependent_vars_selection = rename_vars(dependent_vars_selection)
    dependent_vars_size = rename_vars(dependent_vars_size)
    data = get_relevant_cases(threshold, data, dependent_vars_selection)
    dependent_vars_selection = [i.replace("_installed", "_relevant") for i in
                                dependent_vars_selection]

    x = data[independent_vars]
    x = pd.get_dummies(x, columns=['cy'], prefix='Cy',
                                     drop_first=False)

    y_selection = data[dependent_vars_selection]
    y_size = data[dependent_vars_size]
    y_tec_combinations = y_selection.apply(
            lambda row: tuple(row.index[row >= 1]),
            axis=1
        )
    y_tec_combinations = pd.DataFrame(y_tec_combinations.
                                      apply(lambda x: ', '.join(map(str,x)).
                                            replace("_relevant", "")))
    y_tec_combinations.columns = ["label"]

    x.columns = pd.MultiIndex.from_tuples(
        [('x', col) for col in x.columns],
        names=['Type', 'Var'])
    y_selection.columns = pd.MultiIndex.from_tuples(
        [('tec_selection', col) for col in y_selection.columns],
        names=['Type', 'Var'])
    y_size.columns = pd.MultiIndex.from_tuples(
        [('tec_size', col) for col in y_size.columns],
        names=['Type', 'Var'])
    y_tec_combinations.columns = pd.MultiIndex.from_tuples(
        [('tec_combinations', col) for col in y_tec_combinations.columns],
        names=['Type', 'Var'])

    data_preprocessed = (x.
                         merge(y_selection, left_index=True, right_index=True).
                         merge(y_size, left_index=True, right_index=True).
                         merge(y_tec_combinations, left_index=True, right_index=True)
                         )

    # Label technology combinations

    data_preprocessed.to_excel(root/ "Summary_recoded.xlsx")
    write_summary_stats(data_preprocessed["tec_selection"], results_dir)

else:
    independent_vars = rename_vars(independent_vars)
    dependent_vars_selection = rename_vars(dependent_vars_selection)
    dependent_vars_size = rename_vars(dependent_vars_size)
    dependent_vars_selection = [i.replace("_installed", "_relevant") for i in
                                dependent_vars_selection]
    data_preprocessed = pd.read_excel(root/ "Summary_recoded.xlsx", header=[0,1],
                                      index_col=0)

label_encoder = LabelEncoder()
data_preprocessed[('tec_combinations', "encoded")] = label_encoder.fit_transform(data_preprocessed[('tec_combinations', "label")])

# Split set
(data_train, data_test) = train_test_split(data_preprocessed,
                                                      test_size=0.1,
                                                      random_state=42)


# 1 PREDICT TECHNOLOGY COMBINATIONS SELECTION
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



#
clf = DecisionTreeClassifier(random_state=0, max_leaf_nodes=7)
clf.fit(x_train, y_train)

tree = clf.tree_

plt.show()

class_labels = clf.classes_
n = len(class_labels)
categories_used = label_encoder.inverse_transform(class_labels)

plot_tree(clf, filled=True, feature_names=independent_vars, class_names=categories_used,
          rounded=True)
plt.savefig(results_dir / Path("tree_plots/tree.svg"))

colors = cm.get_cmap('tab20', n).colors  # 'tab20' provides up to 20 distinct colors
category_to_color = {str(category): colors[i] for i, category in enumerate(categories_used)}
category_to_color["Other"] = "gray"
other = 0.05

for node_id in range(tree.node_count):
    print(node_id)
    # Get the counts of each class in the node
    p_data = {}
    n_samples = tree.n_node_samples[node_id]
    p_data["fraction"] = [float(i) for i in tree.value[node_id][0]]
    p_data["categories"] = [str(i) for i in categories_used]

    df_p_data = pd.DataFrame(p_data).fillna(0).sort_values(by="fraction",
                                                        ascending=False)

    df_p_data["counts"] = n_samples * df_p_data["fraction"]
    df_p_data.to_excel(results_dir / Path("tree_plots/counts_node" + str(node_id)
                                          +".xlsx"))
    below_threshold_count = df_p_data[df_p_data["fraction"] < other].sum()
    below_threshold_count["categories"] = "Other"
    df_p_data = df_p_data[df_p_data["fraction"] >= other]
    df_p_data = pd.concat([df_p_data, pd.DataFrame(below_threshold_count).T])

    bar_colors = [category_to_color[category] for category in df_p_data["categories"]]

    # Plot a bar chart for this node
    plt.figure(figsize=(8, 6))
    plt.bar(df_p_data["categories"], df_p_data["counts"], color=bar_colors)
    plt.xticks(rotation=90, ha='right')
    plt.title(f"Node {node_id}")
    plt.ylim([0, 700])
    plt.tight_layout()
    plt.savefig(results_dir / Path("tree_plots/counts_node" + str(node_id) +".svg"))






# Decision Tree
dt_model_combinations = fit_cost_pruning_tree(x_train, y_train, x_test, y_test,
                                              results_dir,
                                              "tec_combinations",
                                              label_encoder, 1)


# 2 PREDICT INDIVIDUAL TECHNOLOGY SELECTION
rf_model_individual_selection = {}
dt_model_individual_selection = {}
for tec in dependent_vars_selection:
    x_train = data_train["x"]
    x_test = data_test["x"]
    y_train = data_train[('tec_selection', tec)]
    y_train = y_train.replace(0, 'no')
    y_train = y_train.replace(1, 'yes')

    label_encoder_tec = LabelEncoder()
    label_encoder_tec.fit(["yes", "no"])
    y_train = label_encoder_tec.transform(y_train)

    y_test = data_test[('tec_selection', tec)]
    y_test = y_test.replace(0, 'no')
    y_test = y_test.replace(1, 'yes')
    y_test = label_encoder_tec.transform(y_test)

    rf_model_individual_selection[tec]  = determine_feature_importances(x_train,
                                                      y_train,
                                                      results_dir,
                                                      tec)

    dt_model_individual_selection[tec] = fit_cost_pruning_tree(x_train, y_train,
                                                               x_test,
                                                           y_test,
                                                  results_dir,
                                                  tec,
                                                  label_encoder_tec)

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
        "t-value": ols_model_individual_sizing[tec].tvalues
    })
    summary_df.to_excel(results_dir / ("OLS_results" + tec + ".xlsx"))
    print(tec)
    print(summary_df)


# CHECK PREDICTION
test_predictions = data_test

pred_tec_combs = rf_model_combinations.predict(test_predictions["x"])


test_predictions[("predictions", "tec_combinations")] = label_encoder.inverse_transform(pred_tec_combs)

for tec in dependent_vars_selection:
    test_predictions[("predictions", tec)] = 0

for idx, row in test_predictions.iterrows():
    tec_comb = row[("predictions", "tec_combinations")].split(", ")
    tec_comb = [t + "_relevant" for t in tec_comb]
    for t in tec_comb:
        test_predictions.loc[idx, ("predictions", t)] = 1

for tec in dependent_vars_size:
    test_predictions[("predictions", tec)] = ols_model_individual_sizing[
        tec].predict(test_predictions["x"][ols_model_individual_sizing[tec].params.index])

    tec_rel = tec.replace("_size", "")
    tec_rel = tec_rel.replace("hydrogenOffshore", "Electrolyzer_offshore")
    tec_rel = tec_rel.replace("_cap_charge", "")
    tec_rel = tec_rel.replace("_cap_discharge", "")
    tec_rel = tec_rel + "_relevant"

    if tec_rel != "electricityOffshore_relevant":
        size_tec = test_predictions[("predictions", tec_rel)]
        test_predictions.loc[size_tec == 0, ("predictions", tec)] = 0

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



# 4 PREDICT TECHNOLOGY SIZES WITH NEURAL NETWORK
# x = data_preprocessed["x"]
# x_names = data_preprocessed["x"].columns
# y = np.array(data_preprocessed["tec_size"])
# y_names = data_preprocessed["tec_size"].columns
#
# x_nn_train, x_nn_test, y_nn_train, y_nn_test = train_test_split(x, y, test_size=0.1,
#                                                     random_state=42)
#
# normalizer = tf.keras.layers.Normalization(axis=-1)
# normalizer.adapt(np.array(x_nn_train))
#
# num_outputs = y.shape[1]
# num_inputs = x.shape[1]
#
# e = {}
# for u in [4, 8, 16, 32, 64, 128]:
#     model = keras.Sequential([
#         # Normalization layer
#         normalizer,
#
#         # Input layer and hidden layers
#         tf.keras.layers.Dense(u, activation='relu'),
#         tf.keras.layers.Dense(int(u/2), activation='relu'),
#         tf.keras.layers.Dense(int(u/2), activation='relu'),
#         tf.keras.layers.Dense(int(u/2), activation='relu'),
#
#         # Output layer
#         tf.keras.layers.Dense(num_outputs, activation='linear')
#
#     ])
#
#     model.compile(loss='mean_absolute_error',
#                   optimizer=tf.keras.optimizers.Adam(0.001))
#
#
#     model.summary()
#
#     history = model.fit(
#         x_nn_train,
#         y_nn_train,
#         validation_split=0.1,
#         verbose=0, epochs=100)
#
#     y_hat = model.predict(x_nn_test)
#     y_hat = pd.DataFrame(y_hat, columns=y_names)
#     y_actual = pd.DataFrame(y_nn_test, columns=y_names)
#
#     errors = abs(y_hat - y_actual)
#     e[u] = errors.sum().sum()












