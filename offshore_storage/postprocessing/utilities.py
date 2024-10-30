from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def get_relevant_cases(t, d):
    relevant_cases = []
    for run in d["run"].unique():
        rel_data = d[(d["run"] == run)]
        min_cost = min(rel_data["total_npv"])
        relevant_cases.append(rel_data[rel_data["total_npv"] <= min_cost + abs(t *
                                                                             min_cost)])
    rel = pd.concat(relevant_cases)
    return rel


def write_summary_stats(d, dir, threshold, independent_vars, dependent_vars):
    # SUMMARY STATS
    summary_stats_all = d.describe()
    summary_stats_all.to_excel(dir / "SummaryStats_all.xlsx")

    # RELEVANT DATA
    all_relevant_data = get_relevant_cases(threshold, d)
    all_relevant_data.to_excel(
        dir / Path("Summary_relevant" + str(threshold) +
                           ".xlsx"),
        merge_cells=False)
    all_relevant_data = all_relevant_data.groupby("run").max().reset_index()
    summary_stats_all = all_relevant_data.describe()

    summary_stats_all.columns = summary_stats_all.columns.str.replace("_", " ")
    dependent_vars = list(pd.Index(dependent_vars).str.replace("_", " "))

    summary_stats_all.to_excel(dir / Path("SummaryStats_relevant_" + str(
        threshold) + ".xlsx"))

    summary_stats_all.loc[["mean", "std"], dependent_vars].T.sort_values(
        by="mean").round(
        4).to_latex(
        buf=dir / Path("SummaryStats_relevant_"+ str(threshold) + ".tex"),
        caption="Mean and standard deviation of pathways chosen")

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


def rename_columns(data, independent_vars):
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
    return data, independent_vars
