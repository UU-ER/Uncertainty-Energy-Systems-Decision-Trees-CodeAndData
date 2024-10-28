import dtreeviz
import pandas as pd
from pathlib import  Path
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder


def get_relevant_cases(t):
    relevant_cases = []
    for run in data["run"].unique():
        rel_data = data[(data["run"] == run)]
        min_cost = min(rel_data["total_npv"])
        relevant_cases.append(rel_data[rel_data["total_npv"] <= min_cost + abs(t *
                                                                             min_cost)])
    rel = pd.concat(relevant_cases)
    return rel


# SETTINGS
include_caes = True
dependent_vars = ["Offshore_storage", "Hydrogen_storage",
                  "Hydrogen_export", "Hydrogen_transport"
                  ]
# dependent_vars = ["Offshore_storage", "Hydrogen_storage", "Hydrogen_export", "Hydrogen_transport"
#                   "Storage_Battery_installed", "Electrolyzer_offshore_installed",
#        "Storage_OffshorePumpedHydro_installed",
#        "Storage_Battery_offshore_installed", "Storage_CAES_installed",
#        "Storage_H2_Cavern_installed", "Electrolyzer_installed",
#        "FuelCell_installed"]

independent_vars = ["ss", "os", "d", "conv_cost", "conv_cap", "value_h2", "on_offshore_connection",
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
           "hydrogenOffshore-gamma"]

# Path & Load data
root = Path("//ad.geo.uu.nl/Users/StaffUsers/6574114/EhubResults/StorageOffshore"
         "/Results_Hypercube/")
if include_caes:
    results_dir = Path("C:/Users/6574114/OneDrive - Universiteit Utrecht/Offshore "
                       "Storage_Full Paper/Results/one_cy/with_caes")
else:
    results_dir = Path("C:/Users/6574114/OneDrive - Universiteit Utrecht/Offshore "
                       "Storage_Full Paper/Results/one_cy/no_caes")
dir = root / "Summary_processed.xlsx"
data = pd.read_excel(dir, index_col=0)

# Filter data
if not include_caes:
    data = data[data["Storage_CAES_installed"] == 0]

data = data[data["solver_status"]=="optimal"]
data = data[["tecs installed", "run", "total_npv"] + independent_vars + dependent_vars]
data["tecs installed"] = data["tecs installed"].str.replace('_size', '')
data["tecs installed"] = data["tecs installed"].str.replace('Storage_', '')
def replace_strings(s):
    s = s.str.replace('Storage_', '')
    s = s.str.replace('-capex_charging_power', '-cp')
    s = s.str.replace('-unit_capex', '-c')
    s = s.str.replace('-gamma', '-c')
    return s

cols = data.columns
cols = replace_strings(cols)
independent_vars = list(replace_strings(pd.Index(independent_vars)))

data.columns = cols

#
# # SUMMARY STATS
# summary_stats_all = data.describe()
# summary_stats_all.to_excel(results_dir / "SummaryStats_all.xlsx")
#
# # RELEVANT DATA
# summary_stats = []
# thresholds = [0.05, 0.10, 0.15, 0.20]
#
#
# for threshold in thresholds:
#     all_relevant_data = get_relevant_cases(threshold)
#     all_relevant_data.to_excel(results_dir / Path("Summary_relevant" + str(threshold) +
#                                ".xlsx"),
#                                merge_cells=False)
#
#     all_relevant_data = all_relevant_data[independent_vars + dependent_vars]
#     all_relevant_data = all_relevant_data.groupby(independent_vars).max().reset_index()
#     summary_stats_all = all_relevant_data.describe()
#     summary_stats_all.to_excel(results_dir / Path("SummaryStats_relevant" + str(
#         threshold) +  ".xlsx"))
#     summary_stats_append = summary_stats_all.loc[["count", "mean"]]
#     summary_stats_append.rename(index={"count": "count"+str(threshold), "mean":
#         "mean"+str(threshold)}, inplace=True)
#     summary_stats.append(summary_stats_append)
#
# pd.concat(summary_stats).to_excel(results_dir / "SummaryStats.xlsx")
# pd.concat(summary_stats)[~pd.concat(summary_stats).index.str.contains(
#     "count")].sort_index().round(5)[dependent_vars].to_latex(
#     buf=results_dir / "SummaryStats.tex",
#     caption="Summary statistics for different thresholds")

# ML
threshold_used = 0.1

data_used = get_relevant_cases(threshold_used)
label_encoder = LabelEncoder()
data_used["Technology_combination"] = label_encoder.fit_transform(data_used['tecs installed'])
data_used = data_used[independent_vars + ["Technology_combination"]]
features = data_used[independent_vars]

labels = data_used["Technology_combination"]

(X_train, X_test, y_train, y_test) = train_test_split(features,
                                               labels,
                                               test_size=0.01,
                                               random_state=42)

# Feature importance
rf = RandomForestClassifier(n_estimators = 1000, random_state = 42, max_depth=5)
rf.fit(X_train, y_train)
predictions = rf.predict(X_train)
accuracy = accuracy_score(y_train, predictions)
importances = rf.feature_importances_
forest_importances = pd.Series(importances, index=features.columns)

print(forest_importances.sort_values())

forest_importances.sort_values().to_excel(results_dir / Path(
    "FeatureImportances_RF_all.xlsx"))
forest_importances.sort_values().round(4).to_latex(
    buf=results_dir / Path("FeatureImportances_RF_all.tex"),
    caption="Feature Importance for all")
#
# # Decision Tree
# dtree = DecisionTreeClassifier()
# path = dtree.cost_complexity_pruning_path(X_train, y_train)
# ccp_alphas, impurities = path.ccp_alphas, path.impurities
#
# clfs = []
# for ccp_alpha in ccp_alphas:
#     clf = DecisionTreeClassifier(random_state=0, ccp_alpha=round(ccp_alpha,5))
#     clf.fit(X_train, y_train)
#     clfs.append(clf)
#
# train_scores = [clf.score(X_train, y_train) for clf in clfs]
# test_scores = [clf.score(X_test, y_test) for clf in clfs]
#
# fig, ax = plt.subplots()
# ax.set_xlabel("alpha")
# ax.set_ylabel("accuracy")
# ax.set_title("Accuracy vs alpha for training and testing sets")
# ax.plot(ccp_alphas, train_scores, marker="o", label="train", drawstyle="steps-post")
# ax.plot(ccp_alphas, test_scores, marker="o", label="test", drawstyle="steps-post")
# ax.legend()
# plt.savefig(results_dir / Path("Accuracy_DT_all.jpg"), dpi=400)
#
# depths = range(1, 5, 1)
# for depth in depths:
#     clf = DecisionTreeClassifier(random_state=0, max_depth=depth)
#     clf.fit(X_train, y_train)
#
#     text_representation = tree.export_text(clf, feature_names=features.columns,
#                                            class_names=label_encoder.classes_)
#     print(text_representation)
#     #
#     # dot_data = export_graphviz(clf, out_file=None,
#     #                 feature_names=independent_vars,
#     #                 filled=False,
#     #                 rounded=True,
#     #                 special_characters=True,
#     #                 class_names=labels.columns,
#     #                )
#     # graph = graphviz.Source(dot_data)
#     # # graph.render("decision_tree")  # Save to file
#     # graph.view()
#
#     x_a = np.array(X_train)
#     y_a = np.array(y_train)
#
#     viz_model  = dtreeviz.model(clf, np.array(X_train), np.array(y_train),
#                    target_name="target",
#                    feature_names=list(features.columns),
#                    class_names=label_encoder.classes_)
#
#     v = viz_model.view()
#     v.save(str(results_dir / "trees" / Path("Tree_all" + str(
#         depth) + ".svg")))
#
#
#
#     tree.plot_tree(clf, feature_names=features.columns, proportion=True,
#                    class_names=True)
#
#     plt.savefig(results_dir / "trees" / Path("Tree_all" + str(
#         depth) + ".jpg"), dpi=400)

