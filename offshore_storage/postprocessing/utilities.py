from pathlib import Path
from sklearn.tree import plot_tree

import dtreeviz
import numpy as np

import pandas as pd
from matplotlib import pyplot as plt, cm as cm
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder


def get_relevant_cases(t, d, tecs):
    relevant_cases = []
    for run in d["run"].unique():
        run_all = d[(d["run"] == run)]
        prio_1 = run_all[run_all["Priority"] == "1"]
        print(run)
        cost_prio1 = prio_1["total_npv"].iloc[0]

        prio_2 = run_all[run_all["Priority"] != "1"]
        prio_2 = prio_2[prio_2["total_npv"] <= cost_prio1 + abs(cost_prio1)*t]


        if len(prio_2) > 0:
            prio_2 = prio_2[min(prio_2[tecs].sum(axis=1)) == prio_2[tecs].sum(axis=1)]
            prio_2 = prio_2[prio_2["total_npv"] == min(prio_2["total_npv"])]
            prio_2 = prio_2.iloc[[0]]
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


def write_summary_stats(d, dir, f_name):
    # SUMMARY STATS
    summary_stats_all = d.describe()

    summary_stats_all.columns = summary_stats_all.columns.str.replace("_", " ")

    summary_stats_all.to_excel(dir / Path(f_name + ".xlsx"))

    summary_stats_all.loc[["mean"], :].T.sort_values(
        by="mean").round(
        4).to_latex(
        buf=dir / Path(f_name + ".tex"),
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

    clf = DecisionTreeClassifier(random_state=0, ccp_alpha=max_alpha)
    clf.fit(x_train, y_train)


    y_train = label_encoder.inverse_transform(y_train)
    new_label_encoder = LabelEncoder()
    y_train = new_label_encoder.fit_transform(y_train)
    clf_plot = DecisionTreeClassifier(random_state=0, ccp_alpha=max_alpha)
    clf_plot.fit(x_train, y_train)
    viz_model = dtreeviz.model(clf_plot, np.array(x_train), np.array(y_train),
                               target_name="target",
                               feature_names=list(x_train.columns),
                               class_names=new_label_encoder.classes_)

    v = viz_model.view()
    v.save(str(dir / Path("DT_" + file_extention + ".svg")))

    if do_max_nodes:
        for max_nodes in [3,4,5,6,7,8,9,10]:
            clf_max_nodes = DecisionTreeClassifier(random_state=0,
                                                max_leaf_nodes=max_nodes)
            clf_max_nodes.fit(x_train, y_train)
            #
            # tree.plot_tree(clf, proportion=True)
            # plt.show()

            viz_model = dtreeviz.model(clf_max_nodes, np.array(x_train), np.array(y_train),
                                       target_name="target",
                                       feature_names=list(x_train.columns),
                                       class_names=label_encoder.classes_)

            v = viz_model.view()
            v.save(str(dir / Path("DT_max_nodes" + str(max_nodes) + file_extention + ".svg")))

    return clf


def preprocessing(dir, independent_vars, dependent_vars_selection, dependent_vars_size):
    threshold = 0.01

    data = pd.read_excel(dir, index_col=0)
    # Filter data
    data = data[data["solver_status"] == "optimal"]
    # Preprocess data
    data = rename_columns(data)
    independent_vars = rename_vars(independent_vars)
    dependent_vars_selection = rename_vars(dependent_vars_selection)
    dependent_vars_size = rename_vars(dependent_vars_size)
    data = get_relevant_cases(threshold, data, dependent_vars_selection)
    dependent_vars_selection = [i.replace("_installed", "_relevant") for i in
                                dependent_vars_selection]

    run_info = pd.DataFrame(data[["run", "total_npv", "demand"]])
    run_info["result_path"] = data.index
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
                                      apply(lambda x: ', '.join(map(str, x)).
                                            replace("_relevant", "")))
    y_tec_combinations.columns = ["label"]

    cf_cols = [col for col in data.columns if col.endswith('_cf')]
    y_cf = data[cf_cols]

    su_cols = [col for col in data.columns if col.endswith('_su')]
    y_su = data[su_cols]

    sd_cols = [col for col in data.columns if col.endswith('_sd')]
    y_sd = data[sd_cols]

    oph_cols = [col for col in data.columns if '_oph_' in col]
    y_oph = data[oph_cols]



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
    y_cf.columns = pd.MultiIndex.from_tuples(
        [('cf', col) for col in y_cf.columns],
        names=['Type', 'Var'])
    y_su.columns = pd.MultiIndex.from_tuples(
        [('su', col) for col in y_su.columns],
        names=['Type', 'Var'])
    y_sd.columns = pd.MultiIndex.from_tuples(
        [('sd', col) for col in y_sd.columns],
        names=['Type', 'Var'])
    y_oph.columns = pd.MultiIndex.from_tuples(
        [('oph', col) for col in y_oph.columns],
        names=['Type', 'Var'])
    run_info.columns = pd.MultiIndex.from_tuples(
        [('run_info', col) for col in run_info.columns],
        names=['Type', 'Var'])
    data_preprocessed = (run_info.
                         merge(x, left_index=True, right_index=True).
                         merge(y_selection, left_index=True, right_index=True).
                         merge(y_size, left_index=True, right_index=True).
                         merge(y_tec_combinations, left_index=True, right_index=True).
                         merge(y_cf, left_index=True, right_index=True).
                         merge(y_su, left_index=True, right_index=True).
                         merge(y_sd, left_index=True, right_index=True).
                         merge(y_oph, left_index=True, right_index=True)
                         )

    # Fix H2 pipeline sizes
    data_preprocessed[('tec_size', 'hydrogenOffshore')] = data_preprocessed[(
        'tec_size', 'Electrolyzer_offshore_size')] * 0.655

    data_preprocessed=data_preprocessed.set_index([("run_info", "run")])
    return data_preprocessed


def plot_fequency_at_node(clf, label_encoder, results_dir, independent_vars):
    tree = clf.tree_
    class_labels = clf.classes_
    n = len(class_labels)
    categories_used = label_encoder.inverse_transform(class_labels)

    plot_tree(clf, filled=True, feature_names=independent_vars,
              class_names=categories_used,
              rounded=True)
    plt.savefig(results_dir / Path("tree_plots/tree.svg"))

    colors = cm.get_cmap('tab20', n).colors  # 'tab20' provides up to 20 distinct colors
    category_to_color = {str(category): colors[i] for i, category in
                         enumerate(categories_used)}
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
                                              + ".xlsx"))
        below_threshold_count = df_p_data[df_p_data["fraction"] < other].sum()
        below_threshold_count["categories"] = "Other"
        df_p_data = df_p_data[df_p_data["fraction"] >= other]
        df_p_data = pd.concat([df_p_data, pd.DataFrame(below_threshold_count).T])

        bar_colors = [category_to_color[category] for category in
                      df_p_data["categories"]]

        # Plot a bar chart for this node
        plt.figure(figsize=(8, 6))
        plt.bar(df_p_data["categories"], df_p_data["counts"], color=bar_colors)
        plt.xticks(rotation=90, ha='right')
        plt.title(f"Node {node_id}")
        plt.ylim([0, 700])
        plt.tight_layout()
        plt.savefig(
            results_dir / Path("tree_plots/counts_node" + str(node_id) + ".svg"))
