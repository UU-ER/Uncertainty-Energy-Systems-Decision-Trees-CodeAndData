from pathlib import Path

import dtreeviz
import numpy as np

import pandas as pd
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

def get_relevant_cases(t, d, tecs):
    relevant_cases = []
    for run in d["run"].unique():
        run_all = d[(d["run"] == run)]
        prio_1 = run_all[run_all["Priority"] == "1"]
        cost_prio1 = prio_1["total_npv"].iloc[0]

        prio_2 = run_all[run_all["Priority"] != "1"]
        prio_2 = prio_2[prio_2["total_npv"] <= cost_prio1 + abs(cost_prio1)*t]


        if len(prio_2) > 0:
            prio_2 = prio_2[min(prio_2[tecs].sum(axis=1)) == prio_2[tecs].sum(axis=1)]
            prio_2 = prio_2[prio_2["total_npv"] == min(prio_2["total_npv"])]
            case = prio_2.copy(deep=True)
        else:
            case = prio_1.copy(deep=True)

        # CODE RELEVANCE
        tecs_installed = prio_1["tecs installed"].iloc[0].replace("'","").strip("("")").split(", ")
        for tec in tecs:
            case[tec.replace("_installed", "_relevant")] = 0

        for tec in tecs_installed:
            tec = tec.replace(",", "")

            # Get runs where technology is not installed
            runs_tec_not_installed = prio_2[prio_2[tec + "_installed"] == 0]


            if len(runs_tec_not_installed["total_npv"])>0:
                if min(runs_tec_not_installed["total_npv"]) >= cost_prio1 + abs(
                        cost_prio1)*t:
                    case[tec + "_relevant"] = 1
            else:
                case[tec + "_relevant"] = 1

        relevant_cases.append(case)
    rel = pd.concat(relevant_cases)
    return rel


def write_summary_stats(d, dir):
    # SUMMARY STATS
    summary_stats_all = d.describe()

    summary_stats_all.columns = summary_stats_all.columns.str.replace("_", " ")

    summary_stats_all.to_excel(dir / Path("SummaryStats.xlsx"))

    summary_stats_all.loc[["mean"], :].T.sort_values(
        by="mean").round(
        4).to_latex(
        buf=dir / Path("SummaryStats_relevant.tex"),
        caption="Mean of technologies chosen")

def determine_feature_importances(X_train, y_train, dir, file_extention):
    rf = RandomForestClassifier(n_estimators=1000, random_state=42)
    rf.fit(X_train, y_train)
    importances = rf.feature_importances_
    forest_importances = pd.Series(importances, index=X_train.columns)

    print(forest_importances.sort_values())

    forest_importances.sort_values().to_excel(dir / Path(
        "FeatureImportances_RF"+ file_extention + ".xlsx"))
    forest_importances.sort_values().round(4).to_latex(
        buf=dir / Path("FeatureImportances_RF"+ file_extention + ".tex"),
        caption="Top-five feature importance for " + file_extention.replace("_",
                                                                       " ").lower())

    return rf

def replace_strings(s):
    s = s.str.replace('Storage_', '')
    s = s.str.replace('-capex_charging_power', '-cp')
    s = s.str.replace('-unit_capex', '-c')
    s = s.str.replace('-gamma', '-c')
    return s

def rename_columns(data):
    data["tecs installed"] = data["tecs installed"].str.replace('_size', '')
    data["tecs installed"] = data["tecs installed"].str.replace('Storage_', '')

    cols = data.columns
    cols = replace_strings(cols)
    data.columns = cols
    return data

def rename_vars(vars):
    vars = list(replace_strings(pd.Index(vars)))
    return vars


def fit_cost_pruning_tree(x_train, y_train, x_test, y_test, dir, file_extention,
                          label_encoder, do_max_nodes = 0):

    dtree = DecisionTreeClassifier()
    path = dtree.cost_complexity_pruning_path(x_train, y_train)
    ccp_alphas, impurities = path.ccp_alphas, path.impurities

    clfs = []
    for ccp_alpha in ccp_alphas:
        clf = DecisionTreeClassifier(random_state=0, ccp_alpha=round(ccp_alpha,5))
        clf.fit(x_train, y_train)
        clfs.append(clf)
    train_scores = [clf.score(x_train, y_train) for clf in clfs]
    test_scores = [clf.score(x_test, y_test) for clf in clfs]

    max_score = max(test_scores)
    scores = pd.DataFrame([ccp_alphas, train_scores, test_scores]).T
    scores.columns = ["alpha", "train_scores", "test_scores"]
    max_alpha = max(scores[scores["test_scores"] == max_score]["alpha"])


    fig, ax = plt.subplots()
    ax.set_xlabel("alpha")
    ax.set_ylabel("accuracy")
    ax.set_title("Accuracy vs alpha for training and testing sets")
    ax.plot(ccp_alphas, train_scores, marker="o", label="train", drawstyle="steps-post")
    ax.plot(ccp_alphas, test_scores, marker="o", label="test", drawstyle="steps-post")
    ax.legend()
    plt.savefig(dir / Path("DT_Accuracy" + file_extention + ".jpg"), dpi=400)

    y_train = label_encoder.inverse_transform(y_train)
    new_label_encoder = LabelEncoder()
    y_train = new_label_encoder.fit_transform(y_train)
    clf = DecisionTreeClassifier(random_state=0, ccp_alpha=max_alpha)
    clf.fit(x_train, y_train)

    viz_model = dtreeviz.model(clf, np.array(x_train), np.array(y_train),
                               target_name="target",
                               feature_names=list(x_train.columns),
                               class_names=new_label_encoder.classes_)

    v = viz_model.view()
    v.save(str(dir / Path("DT_" + file_extention + ".svg")))

    if do_max_nodes:
        for max_nodes in [3,4,5,6,7,8,9,10]:
            clf = DecisionTreeClassifier(random_state=0, max_leaf_nodes=max_nodes)
            clf.fit(x_train, y_train)
            #
            # tree.plot_tree(clf, proportion=True)
            # plt.show()

            viz_model = dtreeviz.model(clf, np.array(x_train), np.array(y_train),
                                       target_name="target",
                                       feature_names=list(x_train.columns),
                                       class_names=new_label_encoder.classes_)

            v = viz_model.view()
            v.save(str(dir / Path("DT_max_nodes" + str(max_nodes) + file_extention + ".svg")))

    return clf
