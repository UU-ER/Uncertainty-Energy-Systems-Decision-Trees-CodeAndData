from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def get_relevant_cases(t, d, tecs):
    relevant_cases = []
    for run in d["run"].unique():
        run_all = d[(d["run"] == run)]
        prio_1 = run_all[run_all["Priority"] == "1"]
        cost_prio1 = (prio_1["total_npv"].iloc[0] +
                      prio_1["demand"].iloc[0] * prio_1["value_h2"].iloc[0])

        for tec in tecs:
            if prio_1[tec].iloc[0] == 1:

                # Get runs where technology is not installed
                runs_tec_not_installed = run_all[run_all[tec] == 0]
                runs_tec_not_installed["cost"] =  \
                    (runs_tec_not_installed["total_npv"] +
                      runs_tec_not_installed["demand"] * runs_tec_not_installed["value_h2"])


                if len(runs_tec_not_installed["cost"])>0:
                    if min(runs_tec_not_installed["cost"]) <= cost_prio1 * t:
                        prio_1[tec.replace("_installed", "_relevant")] = 0
                    else:
                        prio_1[tec.replace("_installed", "_relevant")] = 1
            else:
                prio_1[tec.replace("_installed", "_relevant")] = 0

        relevant_cases.append(prio_1)
    rel = pd.concat(relevant_cases)
    return rel


def write_summary_stats(d, dir, dependent_vars):
    # SUMMARY STATS
    summary_stats_all = d.describe()

    summary_stats_all.columns = summary_stats_all.columns.str.replace("_", " ")
    dependent_vars = list(pd.Index(dependent_vars).str.replace("_", " "))

    summary_stats_all.to_excel(dir / Path("SummaryStats.xlsx"))

    summary_stats_all.loc[["mean", "std"], dependent_vars].T.sort_values(
        by="mean").round(
        4).to_latex(
        buf=dir / Path("SummaryStats_relevant.tex"),
        caption="Mean and standard deviation of technologies chosen")

def determine_feature_importances(X_train, y_train, dir, file_extention):
    rf = RandomForestClassifier(n_estimators=1000, random_state=42)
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

    return rf


def rename_columns(data, independent_vars):
    data["tecs installed"] = data["tecs installed"].str.replace('_size', '')
    data["tecs installed"] = data["tecs installed"].str.replace('Storage_', '')

    def replace_strings(s):
        s = s.str.replace('Storage_', '')
        s = s.str.replace('-capex_charging_power', '-cp')
        s = s.str.replace('-unit_capex', '-c')
        s = s.str.replace('-gamma', '-c')
        s = s.str.replace('hydrogenOffshore', 'hydrogenOffshore_installed')
        return s

    cols = data.columns
    cols = replace_strings(cols)
    independent_vars = list(replace_strings(pd.Index(independent_vars)))
    data.columns = cols
    return data, independent_vars
