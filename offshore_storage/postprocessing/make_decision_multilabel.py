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
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from sklearn.multioutput import MultiOutputClassifier


def get_relevant_cases(t, d):
    relevant_cases = []
    for run in d["run"].unique():
        rel_data = d[(d["run"] == run)]
        min_cost = min(rel_data["total_npv"])
        relevant_cases.append(rel_data[rel_data["total_npv"] <= min_cost + abs(t *
                                                                             min_cost)])
    rel = pd.concat(relevant_cases)
    return rel


def write_summary_stats(d, dir):
    # SUMMARY STATS
    summary_stats_all = d.describe()
    summary_stats_all.to_excel(dir / "SummaryStats_all.xlsx")

    # RELEVANT DATA
    summary_stats = []
    thresholds = [0.02, 0.05, 0.10, 0.15, 0.20]

    for threshold in thresholds:
        all_relevant_data = get_relevant_cases(threshold, d)
        all_relevant_data.to_excel(
            dir / Path("Summary_relevant" + str(threshold) +
                               ".xlsx"),
            merge_cells=False)
        d = d.groupby(independent_vars).max().reset_index()
        summary_stats_all = all_relevant_data.describe()
        summary_stats_all.to_excel(dir / Path("SummaryStats_relevant" + str(
            threshold) + ".xlsx"))
        summary_stats_append = summary_stats_all.loc[["mean"]]
        summary_stats_append.rename(index={"mean":
            "mean" + str(threshold)}, inplace=True)
        summary_stats.append(summary_stats_append)

    pd.concat(summary_stats).to_excel(dir / "SummaryStats_allthresholds.xlsx")
    pd.concat(summary_stats)[~pd.concat(summary_stats).index.str.contains(
        "count")].sort_index().round(5)[dependent_vars].to_latex(
        buf=dir / "SummaryStats.tex",
        caption="Summary statistics for different thresholds")


def determine_feature_importances(X_train, y_train, dir, file_extention):
    rf = RandomForestClassifier(n_estimators=1000, random_state=42, max_depth=5)
    rf.fit(X_train, y_train)
    importances = rf.feature_importances_
    forest_importances = pd.Series(importances, index=X_train.columns)

    print(forest_importances.sort_values())

    forest_importances.sort_values().to_excel(dir / Path(
        "FeatureImportances_RF"+ file_extention + ".xlsx"))
    forest_importances.sort_values().tail(5).round(4).to_latex(
        buf=dir / Path("FeatureImportances_RF"+ file_extention + ".tex"),
        caption="Top-five feature importance for " + file_extention.replace("_",
                                                                       " ").lower())

# SETTINGS
high_trl_only = True
dependent_vars = ["Offshore_storage", "Onshore_storage", "Hydrogen_storage",
                  "Hydrogen_export", "Hydrogen_transport"]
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
         "/Results_Hypercube_wrongH2pipelinedata/")
if high_trl_only:
    results_dir = Path("C:/Users/6574114/OneDrive - Universiteit Utrecht/Offshore "
                       "Storage_Full Paper/Results/one_cy/high_trl")
    independent_vars.remove("Storage_CAES-unit_capex")
    independent_vars.remove("Storage_CAES-capex_charging_power")
    independent_vars.remove("Storage_OffshorePumpedHydro-unit_capex")
    independent_vars.remove("Storage_OffshorePumpedHydro-capex_charging_power")
else:
    results_dir = Path("C:/Users/6574114/OneDrive - Universiteit Utrecht/Offshore "
                       "Storage_Full Paper/Results/one_cy/low_trl")
dir = root / "Summary_processed.xlsx"
data = pd.read_excel(dir, index_col=0)
data["Onshore_storage"] = data["Storage_Battery_installed"].apply(lambda x: 1 if x > 0.1 else 0)

# Filter data
if high_trl_only:
    data = data[data["Storage_CAES_installed"] == 0]
    data = data[data["Storage_OffshorePumpedHydro_installed"] == 0]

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

# LEVEL 1: Pathways in near-optimal solution?
data_l1 = data[["run", "total_npv"] + independent_vars + dependent_vars]
dir_l1 = results_dir / Path("1_pathway_selection")

write_summary_stats(data_l1, dir_l1)
data_l1 = data_l1.groupby("run").max().reset_index()

# Aggregate
threshold_used = 0.02
data_used = get_relevant_cases(threshold_used,data_l1)
data_used["pathways used"] = data_used[dependent_vars].apply(
    lambda row: tuple(row.index[row >= 1]),
    axis=1
)

for var in dependent_vars:
    X_train = data_used[independent_vars]
    y_train = data_used[var]

    (X_train, X_test, y_train, y_test) = train_test_split(X_train,
                                                          y_train,
                                                          test_size=0.001,
                                                          random_state=42)

    # Random Forest
    determine_feature_importances(X_train, y_train, dir_l1, var)

    # Decision trees
    depths = range(1, 5, 1)
    for depth in depths:
        clf = DecisionTreeClassifier(random_state=0, max_depth=depth)
        clf.fit(X_train, y_train)

        text_representation = tree.export_text(clf, feature_names=X_train.columns,
                                               class_names=["no", "yes"])
        print(text_representation)

        x_a = np.array(X_train)
        y_a = np.array(y_train)

        viz_model = dtreeviz.model(clf, np.array(X_train), np.array(y_train),
                                   target_name="target",
                                   feature_names=list(X_train.columns),
                                   class_names=["no", "yes"])

        v = viz_model.view()
        v.save(str(dir_l1 / Path("Tree_distribution" + var + str(
            depth) + ".svg")))

        tree.plot_tree(clf, feature_names=X_train.columns, proportion=True,
                       class_names=["no", "yes"])

        plt.savefig(dir_l1 / Path("Tree_simple" + var + str(
            depth) + ".jpg"), dpi=400)














label_encoder = LabelEncoder()
data_used["Pathway_combination"] = label_encoder.fit_transform(data_used['pathways '
                                                                         'used'])
data_used = data_used[independent_vars + ["Pathway_combination"]]




