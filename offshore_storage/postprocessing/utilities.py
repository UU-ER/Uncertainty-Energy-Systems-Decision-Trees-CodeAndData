import pandas as pd

from offshore_storage.postprocessing.make_decision_tree4 import data


def get_relevant_cases(t):
    rel_data = data[(data["Priority"] == "1")]
    other_relevant_data = []
    for run in data["run"].unique():
        try:
            cost = data[(data["Priority"] == "1") & (data["run"] == run)].loc[:,
                   "total_npv"].values[0]

            other_runs = data[(data["Priority"] != "1") & (data["run"] == run)]

            other_relevant_data.append(
                other_runs[data["total_npv"] <= t * cost])
        except:
            pass
    other_relevant_data.append(rel_data)
    rel = pd.concat(other_relevant_data)
    return rel
