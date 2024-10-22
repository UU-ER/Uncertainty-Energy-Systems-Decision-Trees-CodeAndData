import pandas as pd
from pathlib import  Path
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score


# Path & Load data
root = Path("//ad.geo.uu.nl/Users/StaffUsers/6574114/EhubResults/StorageOffshore"
         "/Results_Hypercube/")
dir = root / "Summary_processed.xlsx"
data = pd.read_excel(dir, index_col=0)
fit = "Classifier"
dependent_vars = ["Hydrogen_transport", "Offshore_storage",
                  "Hydrogen_storage", "Hydrogen_export"]
# dependent_vars = ["Offshore_storage"]

summary_stats = data[dependent_vars].describe()


data = data[data["solver_status"]=="optimal"]

rel_data = data[(data["Priority"] == "1")]
other_relevant_data = []
for run in data["run"].unique():
    try:
        cost = data[(data["Priority"] == "1") & (data["run"] == run)].loc[:,
               "total_npv"].values[0]

        other_runs = data[(data["Priority"] != "1") & (data["run"] == run)]

        other_relevant_data.append(other_runs[data["total_npv"] <= 0.9 * cost])
    except:
        pass

other_relevant_data.append(rel_data)
all_relevant_data = pd.concat(other_relevant_data)
all_relevant_data.to_excel(root / "Summary_relevant.xlsx", merge_cells=False)

for dependent_var in dependent_vars:

    features = all_relevant_data[["ss", "os", "d", "conv_cost", "conv_cap",
           "cy", "value_h2", "on_offshore_connection",
           "Storage_Battery-unit_capex", "Storage_Battery-capex_charging_power",
           "Electrolyzer_offshore-unit_capex",
           "Storage_OffshorePumpedHydro-unit_capex",
           "Storage_OffshorePumpedHydro-capex_charging_power",
           "Storage_Battery_offshore-unit_capex",
           "Storage_Battery_offshore-capex_charging_power",
           "Storage_CAES-unit_capex", "Storage_CAES-capex_charging_power",
           "Storage_H2_Cavern-unit_capex",
           "Storage_H2_Cavern-capex_charging_power", "Electrolyzer-unit_capex",
           "FuelCell-unit_capex", "electricityOffshore-gamma",
           "hydrogenOffshore-gamma"]]
    # features = all_relevant_data[["ss", "os", "d", "conv_cost", "conv_cap",
    #        "value_h2", "on_offshore_connection"]]
    labels = all_relevant_data[dependent_var]

    # DECISION TREE
    (X_train, X_test, y_train, y_test) = train_test_split(features,
                                                   labels,
                                                   test_size=0.2,
                                                   random_state=42)
    dtree = DecisionTreeClassifier()
    path = dtree.cost_complexity_pruning_path(X_train, y_train)
    ccp_alphas, impurities = path.ccp_alphas, path.impurities

    clfs = []
    for ccp_alpha in ccp_alphas:
        clf = DecisionTreeClassifier(random_state=0, ccp_alpha=ccp_alpha)
        clf.fit(X_train, y_train)
        clfs.append(clf)
    print(
        "Number of nodes in the last tree is: {} with ccp_alpha: {}".format(
            clfs[-1].tree_.node_count, ccp_alphas[-1]
        )
    )

    train_scores = [clf.score(X_train, y_train) for clf in clfs]
    test_scores = [clf.score(X_test, y_test) for clf in clfs]

    fig, ax = plt.subplots()
    ax.set_xlabel("alpha")
    ax.set_ylabel("accuracy")
    ax.set_title("Accuracy vs alpha for training and testing sets")
    ax.plot(ccp_alphas, train_scores, marker="o", label="train", drawstyle="steps-post")
    ax.plot(ccp_alphas, test_scores, marker="o", label="test", drawstyle="steps-post")
    ax.legend()
    plt.savefig("./trees/" + labels.name + "_Accuracy.jpg", dpi=400)

    # plt.show()

    clf = DecisionTreeClassifier(random_state=0, ccp_alpha=0.008)
    clf.fit(X_train, y_train)
    tree.plot_tree(clf, feature_names=features.columns, proportion=True)

    plt.savefig("./trees/" + labels.name + ".jpg", dpi=400)

















    #
    #
    #
    #
    #
    #
    #
    #
    # depths = range(1, 5, 1)
    # for depth in depths:
    #     dtree = DecisionTreeClassifier(max_depth=depth)
    #     dtree = dtree.fit(features, labels)
    #
    #     tree.plot_tree(dtree, feature_names=features.columns, proportion=True)
    #
    #     plt.savefig("./trees/" + labels.name + str(depth) + ".jpg", dpi=400)
    #
    # # RANDOM FOREST
    # (train_features, test_features,
    #  train_labels, test_labels) = train_test_split(features,
    #                                                labels,
    #                                                test_size = 0.1,
    #                                                random_state = 42)
    #
    # depths = [8]
    # for depth in depths:
    #     if fit == "Classifier":
    #         rf = RandomForestClassifier(n_estimators = 100, random_state = 42, max_depth=depth)
    #         # rf = DecisionTreeClassifier(max_depth=depth)
    #     # else:
    #     #     rf = RandomForestRegressor(n_estimators = 100, random_state = 42)
    #
    #     rf.fit(train_features, train_labels.ravel())
    #     predictions = rf.predict(test_features)
    #     errors = abs(test_labels - predictions)
    #     total_errors = np.sum(errors)
    #     accuracy = accuracy_score(test_labels, predictions)
    #     importances = rf.feature_importances_
    #     forest_importances = pd.Series(importances, index=features.columns)
    #
    #     std = np.std([tree.feature_importances_ for tree in rf.estimators_], axis=0)
    #
    #     fig, ax = plt.subplots(figsize=(20, 8))  # Adjust width and height as needed
    #     forest_importances.plot.bar(ax=ax)
    #     ax.set_title("Feature importances using MDI")
    #     ax.set_ylabel("Mean decrease in impurity")
    #     fig.tight_layout()
    #
    #     plt.savefig("./trees/" + labels.name + "RF_FeatureImportance" + ".jpg",
    #                 dpi=400)
    #
    #
    #     print(depth)
    #     print(accuracy)
    #     print(forest_importances.sort_values())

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
#
#
#
#
#
#
#
#
#
# all_cols = data.columns
# independent_vars = all_cols[30:54]
# dedependent_var = "tecs installed"
#
# # On all
# predict_storage_decision_tree(data, independent_vars, dedependent_var,  "all")
#
#
# # Cost only
# data_cost = data_f[
#     (data_f["emission_red"] == 1) &
#     (data_f["conv_cap"] == 1)
# ]
# independent_var = ["d", "ss", "os", "conv_cost"]
# predict_storage_decision_tree(data_cost, independent_var, "Battery", "cost")
#
# # Reduced conv_cap
# data_conv_cap = data_f[
#     (data_f["emission_red"] == 1) &
#     (data_f["conv_cap"] < 1)
# ]
# independent_var = ["d", "ss", "os", "conv_cap", "conv_cost"]
# predict_storage_decision_tree(data_cost, independent_var,"Battery",  "conv_cap")
#
#
# # Reduced emission reduction
# data_emissions = data_f[
#     (data_f["emission_red"] < 1) &
#     (data_f["conv_cap"] == 1)
# ]
# independent_var = ["d", "ss", "os", "conv_cost", "emission_red"]
# predict_storage_decision_tree(data_cost, independent_var, "Battery", "emissions")
#
#
#
#
#
# features = data_f[["d", "ss", "os", "conv_cost", "emission_red", "conv_cap"]]
# labels = data_f["Battery"]
#
# (train_features, test_features,
#  train_labels, test_labels) = train_test_split(features,
#                                                labels,
#                                                test_size = 0.25,
#                                                random_state = 42)
#
# # Random forest
# depths = range(1, 12, 1)
#
# for depth in depths:
#     if fit == "Classifier":
#         rf = RandomForestClassifier(n_estimators = 100, random_state = 42, max_depth=depth)
#         # rf = DecisionTreeClassifier(max_depth=depth)
#     else:
#         rf = RandomForestRegressor(n_estimators = 100, random_state = 42)
#
#     rf.fit(train_features, train_labels.ravel())
#     predictions = rf.predict(test_features)
#     errors = abs(test_labels - predictions)
#     total_errors = np.sum(errors)
#     accuracy = accuracy_score(test_labels, predictions)
#     print(depth)
#     print(accuracy)
#     #
#     #     tree.plot_tree(rf, feature_names=independent_var, proportion=True, filled=True)
#     #
#     #     plt.savefig("total_storage" + str(depth) +".jpg", dpi=400)
