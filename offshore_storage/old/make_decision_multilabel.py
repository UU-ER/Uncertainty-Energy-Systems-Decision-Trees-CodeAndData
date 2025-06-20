import dtreeviz
import pandas as pd
from pathlib import  Path
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import statsmodels.api as sm
import seaborn as sns
from sklearn.metrics import accuracy_score

from offshore_storage.postprocessing.utilities import get_relevant_cases, \
    write_summary_stats, determine_feature_importances, rename_columns

# SETTINGS
threshold = 0.02

dependent_vars_tecs = ["Battery_installed", "Electrolyzer_offshore_installed",
       "Battery_offshore_installed", "H2_Cavern_installed",
       "Electrolyzer_installed", "FuelCell_installed"]
dependent_vars_pathways = ["Electricity storage", "Hydrogen production",
       "Hydrogen storage", "Hydrogen transport"]
independent_vars = ["ss", "os", "d", "conv_cost", "conv_cap", "value_h2",
                    "h2_intake", "cy",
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
root = Path("//Soliscom.uu.nl/geo/USERS/StaffUsers/6574114/EhubResults/StorageOffshore"
         "/Results_HighTRL_cys_corrected_em_full_sample/")
root_test = Path("//Soliscom.uu.nl/geo/USERS/StaffUsers/6574114/EhubResults/StorageOffshore"
         "/Results_HighTRL_cys_corrected_em_full_sample/")
results_dir = Path("C:/Users/6574114/OneDrive - Universiteit Utrecht/Offshore "
                   "Storage_Full Paper/Results/all_cys/high_trl")
dir = root / "Summary_processed.xlsx"
data = pd.read_excel(dir, index_col=0)

# Filter data
data = data[data["solver_status"] =="optimal"]

# Rename
data, independent_vars = rename_columns(data, independent_vars)

# Get relevant data
data = get_relevant_cases(threshold, data, dependent_vars_tecs)

# LEVEL 1.1: Technology relevance (no split on conv_cap)
dir_l1 = results_dir
data.to_excel(dir_l1/ "Summary_recoded.xlsx")
dependent_vars_tecs = [i.replace("_installed", "_relevant") for i in
                      dependent_vars_tecs]

data_l1 = data[["run", "total_npv"] + independent_vars + dependent_vars_tecs]

write_summary_stats(data_l1, dir_l1, dependent_vars_tecs)

# Prepare data
def prepare_data(d):
    x = d[independent_vars]
    y = d[dependent_vars_tecs]
    y = y.apply(
        lambda row: tuple(row.index[row >= 1]),
        axis=1
    )
    y = y.apply(lambda x: ', '.join(map(str, x)).replace("_relevant", ""))
    return x, y


label_encoder = LabelEncoder()

x, y = prepare_data(data_l1)
y = label_encoder.fit_transform(y)

(X_train, X_test, y_train, y_test) = train_test_split(x,
                                                      y,
                                                      test_size=0.1,
                                                      random_state=42)

# RF with climate year
rf_model = determine_feature_importances(X_train, y_train, dir_l1, "all")
predictions = rf_model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

predictions_actual = pd.DataFrame([label_encoder.inverse_transform(y_test),
              label_encoder.inverse_transform(predictions)]).T
predictions_actual.columns = ["Actual", "Prediction"]
predictions_actual.to_excel(dir_l1/ "RF_Predictions_vs_Actual.xlsx")

print(accuracy)

# RF without climate year
rf_model_nocy = determine_feature_importances(X_train.drop(columns=["cy"]), y_train,
                                           dir_l1,
    "all_nocy")
predictions = rf_model_nocy.predict(X_test.drop(columns=["cy"]))
accuracy = accuracy_score(y_test, predictions)

predictions_actual = pd.DataFrame([label_encoder.inverse_transform(y_test),
              label_encoder.inverse_transform(predictions)]).T
predictions_actual.columns = ["Actual", "Prediction"]
predictions_actual.to_excel(dir_l1/ "RF_Predictions_vs_Actual_no_cy.xlsx")
print(accuracy)


dtree = DecisionTreeClassifier()
path = dtree.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas, impurities = path.ccp_alphas, path.impurities

clfs = []
for ccp_alpha in ccp_alphas:
    clf = DecisionTreeClassifier(random_state=0, ccp_alpha=round(ccp_alpha,5))
    clf.fit(X_train, y_train)
    clfs.append(clf)
train_scores = [clf.score(X_train, y_train) for clf in clfs]
test_scores = [clf.score(X_test, y_test) for clf in clfs]

max_score = max(test_scores)
scores = pd.DataFrame([ccp_alphas, train_scores, test_scores]).T
scores.columns = ["alpha", "train_scores", "test_scores"]
max_alpha = scores[scores["test_scores"] == max_score]["alpha"]


fig, ax = plt.subplots()
ax.set_xlabel("alpha")
ax.set_ylabel("accuracy")
ax.set_title("Accuracy vs alpha for training and testing sets")
ax.plot(ccp_alphas, train_scores, marker="o", label="train", drawstyle="steps-post")
ax.plot(ccp_alphas, test_scores, marker="o", label="test", drawstyle="steps-post")
ax.legend()
plt.savefig(dir_l1 / Path("Accuracy_DT_all_pathway_combinations.jpg"), dpi=400)


for alpha in max_alpha:
    clf = DecisionTreeClassifier(random_state=0, ccp_alpha=alpha)
    clf.fit(X_train, y_train)

    viz_model = dtreeviz.model(clf, np.array(X_train), np.array(y_train),
                               target_name="target",
                               feature_names=list(X_train.columns),
                               class_names=label_encoder.classes_)

    v = viz_model.view()
    v.save(str(dir_l1 / Path("Tree_all_max_alpha" + str(alpha)+ ".svg")))


# tec size
ols_model = {}
for tec in dependent_vars_tecs:
    y_train = data_l1.loc[X_train.index, tec]

    # Fit regression model
    X_train_reg = X_train[y_train==1].drop(columns=["cy"])
    y_train_idx = y_train[y_train==1].index
    print(len(X_train_reg))
    if len(X_train_reg) >= 100:
        y_train_reg = data.loc[y_train_idx,:][tec.replace("_relevant", "_size")]

        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train_reg, y_train_reg)
        importances = rf.feature_importances_
        forest_importances = pd.Series(importances, index=X_train.drop(columns=[
            "cy"]).columns).sort_values(ascending=False).cumsum()

        independent_vars_reg = list(forest_importances[forest_importances<=0.9].index)
        print(forest_importances)

        X_train_reg = sm.add_constant(X_train_reg[independent_vars_reg])
        ols_model[tec] = sm.OLS(y_train_reg, X_train_reg).fit()
        summary_df = pd.DataFrame({
            "Coefficient": ols_model[tec].params,
            "t-value": ols_model[tec].tvalues,
            "P-value": ols_model[tec].pvalues
        })
        print(summary_df)

# Predict technology sizes
y_test_reg = data.loc[X_test.index, :]

predictions = rf_model_nocy.predict(X_test.drop(columns=["cy"]))
predictions = pd.DataFrame([label_encoder.inverse_transform(predictions)]).T
predictions.columns = ["Technology selection (predicted)"]
predictions["Technology selection (actual)"] = label_encoder.inverse_transform(y_test)

for tec in dependent_vars_tecs:
    tec_name = tec.replace("_relevant", "")
    predictions[tec.replace("_relevant", " size (actual)")] = y_test_reg[tec.replace(
        "_relevant", "_size")].to_list()

    if tec in ols_model:
        size_prediction = ols_model[tec].predict(X_test.drop(columns=["cy"]))
    else:
        size_prediction = 0





# summary_df["t-value"] = summary_df["t-value"].abs()
#
# summary_df.sort_values(by="t-value", ascending=False).to_excel(dir_l0 / Path(
#     "OLS_results_"+ var + ".xlsx"))
# summary_df.sort_values(by="t-value", ascending=False).round(4).to_latex(
#     buf=dir_l0 / Path("OLS_results_"+ var + ".tex"),
#     caption="Coefficients of a multivariate regression analysis for " +
#             var.replace("_"," ").lower())



# dtree = DecisionTreeClassifier()
# path = dtree.cost_complexity_pruning_path(X_train, y_train)
# ccp_alphas, impurities = path.ccp_alphas, path.impurities
#
# clfs = []
# for ccp_alpha in ccp_alphas:
#     clf = DecisionTreeClassifier(random_state=0, ccp_alpha=round(ccp_alpha, 5))
#     clf.fit(X_train, y_train)
#     clfs.append(clf)
# train_scores = [clf.score(X_train, y_train) for clf in clfs]
# test_scores = [clf.score(X_test, y_test) for clf in clfs]
#
# max_score = max(test_scores)
# scores = pd.DataFrame([ccp_alphas, train_scores, test_scores]).T
# scores.columns = ["alpha", "train_scores", "test_scores"]
# max_alpha = max(scores[scores["test_scores"] == max_score]["alpha"])

clf = DecisionTreeClassifier(random_state=0, max_leaf_nodes=5)
clf.fit(X_train.drop(columns=["cy"]), y_train)

viz_model = dtreeviz.model(clf, np.array(X_train.drop(columns=["cy"])), np.array(y_train),
                           target_name="target",
                           feature_names=list(X_train.drop(columns=["cy"]).columns),
                           class_names=["No", "Yes"])

v = viz_model.view()
v.save(str(dir_l1 / Path("Tree_" + tec + ".svg")))





#
#
# # Decision Tree
# max_nodes = range(2, 11, 1)
# for max_node in max_nodes:
#     clf = DecisionTreeClassifier(random_state=0, max_leaf_nodes=max_node)
#     clf.fit(X_train, y_train)
#
#     viz_model = dtreeviz.model(clf, np.array(X_train), np.array(y_train),
#                                target_name="target",
#                                feature_names=list(X_train.columns),
#                                class_names=label_encoder.classes_)
#
#     v = viz_model.view()
#     v.save(str(dir_l1 / Path("Tree_all" + str(max_node) + ".svg")))
#
#     tree.plot_tree(clf, feature_names=X_train.columns, proportion=True,
#                    class_names=label_encoder.classes_)
#
#     plt.savefig(dir_l1 / Path("Tree_simple" + str(max_node) + ".jpg"), dpi=400)


#
# # Level 1.2: Technology relevance (split on conv_cap)
# X_train = pd.DataFrame(data_l1["conv_cap"])
# y_train = data_l1[dependent_vars_tecs]
#
# y_train = y_train.apply(
#     lambda row: tuple(row.index[row >= 1]),
#     axis=1
# )
# y_train = y_train.apply(lambda x: ', '.join(map(str, x)).replace("_relevant", ""))
#
# label_encoder = LabelEncoder()
# y_train = label_encoder.fit_transform(y_train)
# determine_feature_importances(X_train, y_train, dir_l1, "conv_cap")
# clf = DecisionTreeClassifier(random_state=0, max_leaf_nodes=3)
# clf.fit(X_train, y_train)
#
# viz_model = dtreeviz.model(clf, np.array(X_train), np.array(y_train),
#                            target_name="target",
#                            feature_names=list(X_train.columns),
#                            class_names=label_encoder.classes_)
#
# v = viz_model.view()
# v.save(str(dir_l1 / Path("Tree_conv_cap_split.svg")))
#
# tree.plot_tree(clf, feature_names=X_train.columns, proportion=True,
#                class_names=label_encoder.classes_)
#
# plt.savefig(dir_l1 / Path("Tree_conv_cap_split.jpg"), dpi=400)
# split_values = clf.tree_.threshold[clf.tree_.children_left != clf.tree_.children_right]
# split_values.sort()
#
# split_dict = {
#     "l": [0, split_values[0]],
#     "m": [split_values[0], split_values[1]],
#     "h": [split_values[1], 1],
#               }
#
# # Do decision tree for each technology path and conv_cap cluster
# for conv_cap_cluster in ["l", "m", "h"]:
#     data_cluster = data_l1[
#         (data_l1["conv_cap"] >= split_dict[conv_cap_cluster][0]) &
#         (data_l1["conv_cap"] <= split_dict[conv_cap_cluster][1])
#     ]
#
#     # SPLIT CONV_CAP
#     X_train = data_cluster[independent_vars]
#     y_train = data_cluster[dependent_vars_tecs]
#
#     y_train = y_train.apply(
#         lambda row: tuple(row.index[row >= 1]),
#         axis=1
#     )
#     y_train = y_train.apply(lambda x: ', '.join(map(str, x)).replace("_relevant", ""))
#
#     label_encoder = LabelEncoder()
#     y_train = label_encoder.fit_transform(y_train)
#     determine_feature_importances(X_train, y_train, dir_l1, conv_cap_cluster)
#
#     max_nodes = range(2, 11, 1)
#     for max_node in max_nodes:
#         clf = DecisionTreeClassifier(random_state=0, max_leaf_nodes=max_node)
#         clf.fit(X_train, y_train)
#
#         viz_model = dtreeviz.model(clf, np.array(X_train), np.array(y_train),
#                                    target_name="target",
#                                    feature_names=list(X_train.columns),
#                                    class_names=label_encoder.classes_)
#
#         v = viz_model.view()
#         v.save(str(dir_l1 / Path("Tree_" + conv_cap_cluster + str(max_node) + ".svg")))
#
#         tree.plot_tree(clf, feature_names=X_train.columns, proportion=True,
#                        class_names=label_encoder.classes_)
#
#         plt.savefig(dir_l1 / Path("Tree_simple_" + conv_cap_cluster
#                                   + ".jpg"), dpi=400)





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
    #
    #
    #
    #
    #
    #
    #
    # for var in dependent_vars:
    #     X_train = data_cluster[independent_vars]
    #     y_train = data_cluster[var]
    #
    #     if y_train.std() != 0:
    #
    #         # Random Forest
    #         determine_feature_importances(X_train, y_train, dir_l1, conv_cap_cluster
    #                                       + "_"
    #                                       + var)
    #
    #         # Decision trees
    #         depths = range(2, 11, 1)
    #         for depth in depths:
    #             clf = DecisionTreeClassifier(random_state=0, max_depth=depth)
    #             clf.fit(X_train, y_train)
    #
    #             viz_model = dtreeviz.model(clf, np.array(X_train), np.array(y_train),
    #                                        target_name="target",
    #                                        feature_names=list(X_train.columns),
    #                                        class_names=["no", "yes"])
    #
    #             v = viz_model.view()
    #             v.save(str(dir_l1 / Path("Tree_" + conv_cap_cluster
    #                                       + "_" + var + str(
    #                 depth) + ".svg")))
    #
    #             tree.plot_tree(clf, feature_names=X_train.columns, proportion=True,
    #                            class_names=["no", "yes"])
    #
    #             plt.savefig(dir_l1 / Path("Tree_simple_" + conv_cap_cluster
    #                                       + "_" + str(depth) + ".jpg"), dpi=400)
#
# # LEVEL 2: Pathways interactions?
# data_l2 = data[["run", "total_npv"] + independent_vars + dependent_vars]
# dir_l2 = results_dir / Path("2_pathway_interaction")
#
# data_used = get_relevant_cases(threshold, data_l2)
#
# for var in dependent_vars:
#     X_train = data_used[data_used[var]==1][independent_vars]
#     y_train = data_used[data_used[var]==1][list(filter(lambda x: x != var, dependent_vars))]
#
#     y_train = y_train.apply(
#         lambda row: tuple(row.index[row >= 1]),
#         axis=1
#     )
#     y_train = y_train.apply(lambda x: ', '.join(map(str, x)))
#
#
#     label_encoder = LabelEncoder()
#     y_train = label_encoder.fit_transform(y_train)
#
#     if len(y_train) > 0:
#         # Random Forest
#         determine_feature_importances(X_train, y_train, dir_l2, var)
#
#         # Decision trees
#         depths = range(2, 5, 1)
#         for depth in depths:
#             clf = DecisionTreeClassifier(random_state=0, max_depth=depth)
#             clf.fit(X_train, y_train)
#
#             text_representation = tree.export_text(clf, feature_names=X_train.columns,
#                                                    class_names=label_encoder.classes_)
#             print(text_representation)
#
#             viz_model = dtreeviz.model(clf, np.array(X_train), np.array(y_train),
#                                        target_name="target",
#                                        feature_names=list(X_train.columns),
#                                        class_names=label_encoder.classes_)
#
#             v = viz_model.view()
#             v.save(str(dir_l2 / Path("Tree_distribution" + var + str(
#                 depth) + ".svg")))
#
#             tree.plot_tree(clf, feature_names=X_train.columns, proportion=True,
#                            class_names=label_encoder.classes_)
#
#             plt.savefig(dir_l2 / Path("Tree_simple" + var + str(
#                 depth) + ".jpg"), dpi=400)
# dependent_vars_tecs = [i.replace("_installed", "_relevant") for i in dependent_vars_tecs]
# data['Electricity storage'] = (data[['Battery_relevant','Battery_offshore_relevant']].
#                            apply(lambda row: 1 if sum(row.values)>=1 else 0, axis=1))
# data['Hydrogen production'] = (data[['Electrolyzer_relevant','Electrolyzer_offshore_relevant']].
#                            apply(lambda row: 1 if sum(row.values)>=1 else 0, axis=1))
# data['Hydrogen storage'] = (data[['H2_Cavern_relevant']].
#                            apply(lambda row: 1 if sum(row.values)>=1 else 0, axis=1))
# data['Hydrogen transport'] = (data[['hydrogenOffshore_relevant']].
#                            apply(lambda row: 1 if sum(row.values)>=1 else 0, axis=1))
#
# # LEVEL 0: parameter relevance for emissions and costs
# data_used = data_used[["total_npv", "emissions_net", "run"] + independent_vars]
# dir_l0 = results_dir / Path("0_regression_analysis")
#
#
# for var in ["total_npv", "emissions_net"]:
#     plot_vars = ["conv_cap", "ss", "os", "conv_cost", "value_h2"]
#     g = sns.PairGrid(data_used, x_vars=plot_vars, y_vars=var)
#     g.map_diag(sns.histplot, color=".3")
#     g.map_offdiag(sns.scatterplot)
#     plt.savefig(dir_l0 / Path("Scatter" + var + ".png"), dpi=800,
#                 bbox_inches='tight')
#
#     X_train = data_used[independent_vars]
#     y_train = data_used[var]
#     X_train = sm.add_constant(X_train)
#     ols_results = sm.OLS(y_train, X_train).fit()
#     summary_df = pd.DataFrame({
#         "Coefficient": ols_results.params,
#         "t-value": ols_results.tvalues,
#         "P-value": ols_results.pvalues
#     })
#     summary_df["t-value"] = summary_df["t-value"].abs()
#
#     summary_df.sort_values(by="t-value", ascending=False).to_excel(dir_l0 / Path(
#         "OLS_results_"+ var + ".xlsx"))
#     summary_df.sort_values(by="t-value", ascending=False).round(4).to_latex(
#         buf=dir_l0 / Path("OLS_results_"+ var + ".tex"),
#         caption="Coefficients of a multivariate regression analysis for " +
#                 var.replace("_"," ").lower())
#
# # LEVEL 1.0: Pathway relevance (no split on conv_cap)
# data_l1 = data[["run", "total_npv"] + independent_vars + dependent_vars_pathways]
# dir_l1 = results_dir / Path("1_pathway_selection")
#
# write_summary_stats(data_l1, dir_l1, dependent_vars_pathways)
#
# # Prepare data
# x = data_l1[independent_vars]
# y = data_l1[dependent_vars_pathways]
# y = y.apply(
#     lambda row: tuple(row.index[row >= 1]),
#     axis=1
# )
# y = y.apply(lambda x: ', '.join(map(str, x)).replace("_relevant", ""))
# label_encoder = LabelEncoder()
# y = label_encoder.fit_transform(y)
#
#
# X_train = x
# y_train = y
# # (X_train, X_test, y_train, y_test) = train_test_split(x,
# #                                                y,
# #                                                test_size=0.1,
# #                                                random_state=42)
#
# rf_model = determine_feature_importances(X_train, y_train, dir_l1, "all_pathways")
# # predictions = rf_model.predict(X_test)
# # accuracy = accuracy_score(y_test, predictions)
# # print(accuracy)
#
# # Decision Tree
# max_nodes = range(2, 11, 1)
# for max_node in max_nodes:
#     clf = DecisionTreeClassifier(random_state=0, max_leaf_nodes=max_node)
#     clf.fit(X_train, y_train)
#
#     viz_model = dtreeviz.model(clf, np.array(X_train), np.array(y_train),
#                                target_name="target",
#                                feature_names=list(X_train.columns),
#                                class_names=label_encoder.classes_)
#
#     v = viz_model.view()
#     v.save(str(dir_l1 / Path("Tree_all_pathways" + str(max_node) + ".svg")))
#
#     tree.plot_tree(clf, feature_names=X_train.columns, proportion=True,
#                    class_names=label_encoder.classes_)
#
#     plt.savefig(dir_l1 / Path("Tree_pathways_simple.jpg"), dpi=400)

