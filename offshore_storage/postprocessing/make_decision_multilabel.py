import dtreeviz
import pandas as pd
from pathlib import  Path
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import statsmodels.api as sm
import seaborn as sns

from offshore_storage.postprocessing.utilities import get_relevant_cases, \
    write_summary_stats, determine_feature_importances, rename_columns

# SETTINGS
threshold = 0.02

dependent_vars = ["Offshore_storage", "Onshore_storage", "Hydrogen_storage",
                  "Hydrogen_export", "Hydrogen_offshore"]

independent_vars = ["ss", "os", "d", "conv_cost", "conv_cap", "value_h2", "h2_intake",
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
         "/Results_HighTRL_2009/")
results_dir = Path("C:/Users/6574114/OneDrive - Universiteit Utrecht/Offshore "
                   "Storage_Full Paper/Results/one_cy/high_trl")
dir = root / "Summary_processed.xlsx"
data = pd.read_excel(dir, index_col=0)

# Filter data
data = data[data["solver_status"]=="optimal"]
data = data[["tecs installed", "run", "total_npv", "emissions_net"] +
            independent_vars +
            dependent_vars]

# Rename
data, independent_vars = rename_columns(data, independent_vars)

# LEVEL 0: parameter relevance for emissions and costs
data_used = get_relevant_cases(threshold, data)

data_used = data_used[["total_npv", "emissions_net", "run"] + independent_vars]
dir_l0 = results_dir / Path("0_regression_analysis")


for var in ["total_npv", "emissions_net"]:
    plot_vars = ["conv_cap", "ss", "os", "conv_cost", "value_h2"]
    g = sns.PairGrid(data_used, x_vars=plot_vars, y_vars=var)
    g.map_diag(sns.histplot, color=".3")
    g.map_offdiag(sns.scatterplot)
    plt.savefig(dir_l0 / Path("Scatter" + var + ".png"), dpi=800,
                bbox_inches='tight')

    X_train = data_used[independent_vars]
    y_train = data_used[var]
    X_train = sm.add_constant(X_train)
    ols_results = sm.OLS(y_train, X_train).fit()
    summary_df = pd.DataFrame({
        "Coefficient": ols_results.params,
        "t-value": ols_results.tvalues,
        "P-value": ols_results.pvalues
    })
    summary_df["t-value"] = summary_df["t-value"].abs()

    summary_df.sort_values(by="t-value", ascending=False).to_excel(dir_l0 / Path(
        "OLS_results_"+ var + ".xlsx"))
    summary_df.sort_values(by="t-value", ascending=False).round(4).to_latex(
        buf=dir_l0 / Path("OLS_results_"+ var + ".tex"),
        caption="Coefficients of a multivariate regression analysis for " +
                var.replace("_"," ").lower())



# LEVEL 1: Pathways in near-optimal solution
data_l1 = data[["run", "total_npv"] + independent_vars + dependent_vars]
dir_l1 = results_dir / Path("1_pathway_selection")

write_summary_stats(data_l1, dir_l1, threshold, independent_vars, dependent_vars)
data_l1 = data_l1.groupby("run").max().reset_index()

data_used = get_relevant_cases(threshold, data_l1)

# SPLIT CONV_CAP
X_train = pd.DataFrame(data_used["conv_cap"])
y_train = data_used[dependent_vars]

y_train = y_train.apply(
    lambda row: tuple(row.index[row >= 1]),
    axis=1
)
y_train = y_train.apply(lambda x: ', '.join(map(str, x)))

label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(y_train)
determine_feature_importances(X_train, y_train, dir_l1, "conv_cap")
clf = DecisionTreeClassifier(random_state=0, max_leaf_nodes=3)
clf.fit(X_train, y_train)

viz_model = dtreeviz.model(clf, np.array(X_train), np.array(y_train),
                           target_name="target",
                           feature_names=list(X_train.columns),
                           class_names=label_encoder.classes_)

v = viz_model.view()
v.save(str(dir_l1 / Path("Tree_conv_cap_split.svg")))

tree.plot_tree(clf, feature_names=X_train.columns, proportion=True,
               class_names=label_encoder.classes_)

plt.savefig(dir_l1 / Path("Tree_conv_cap_split.jpg"), dpi=400)
split_values = clf.tree_.threshold[clf.tree_.children_left != clf.tree_.children_right]
split_values.sort()

split_dict = {
    "l": [0, split_values[0]],
    "m": [split_values[0], split_values[1]],
    "h": [split_values[1], 1],
              }

# Do decision tree for each technology path and conv_cap cluster
for conv_cap_cluster in ["l", "m", "h"]:
    data_cluster = data_used[
        (data_used["conv_cap"] >= split_dict[conv_cap_cluster][0]) &
        (data_used["conv_cap"] <= split_dict[conv_cap_cluster][1])
    ]

    # SPLIT CONV_CAP
    X_train = data_cluster[independent_vars]
    y_train = data_cluster[dependent_vars]

    y_train = y_train.apply(
        lambda row: tuple(row.index[row >= 1]),
        axis=1
    )
    y_train = y_train.apply(lambda x: ', '.join(map(str, x)))

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train)
    determine_feature_importances(X_train, y_train, dir_l1, conv_cap_cluster)

    depths = range(1, 5, 1)
    for depth in depths:
        clf = DecisionTreeClassifier(random_state=0, max_depth=depth)
        clf.fit(X_train, y_train)

        viz_model = dtreeviz.model(clf, np.array(X_train), np.array(y_train),
                                   target_name="target",
                                   feature_names=list(X_train.columns),
                                   class_names=label_encoder.classes_)

        v = viz_model.view()
        v.save(str(dir_l1 / Path("Tree_" + conv_cap_cluster + str(depth) + ".svg")))

        tree.plot_tree(clf, feature_names=X_train.columns, proportion=True,
                       class_names=label_encoder.classes_)

        plt.savefig(dir_l1 / Path("Tree_simple_" + conv_cap_cluster
                                  + ".jpg"), dpi=400)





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
    #         depths = range(1, 5, 1)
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
