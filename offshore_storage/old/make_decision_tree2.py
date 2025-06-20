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


def predict_storage_decision_tree(data, independent_var, dependent_var, case):

    X = data[independent_var]
    y = data[dependent_var]

    depths = range(1, 5, 1)
    for depth in depths:
        dtree = DecisionTreeClassifier(max_depth=depth)
        dtree = dtree.fit(X, y)

        tree.plot_tree(dtree, feature_names=independent_var, proportion=True)

        plt.savefig("./trees/" + case + str(depth) + ".jpg", dpi=400)


# Path & Load data
root = Path("//Soliscom.uu.nl/geo/USERS/StaffUsers/6574114/EhubResults/StorageOffshore"
         "/Results/")
dir = root / "Summary_processed.xlsx"
data = pd.read_excel(dir)

drop_tec = "Storage_CAES_size"

fit = "Classifier"


# Remove baseline
data_f = data.dropna()
data_f = data_f[data_f["Storage_CAES_size"] <= 1]
data_f.drop(columns=drop_tec, inplace=True)

# Get if storage is installed
tecs = ["Storage_Battery_size",
"Electrolyzer_offshore_size",
"Storage_OffshorePumpedHydro_size",
"Storage_Battery_offshore_size",
"Storage_CAES_size",
"Storage_H2_Cavern_size",
"Electrolyzer_size",
"FuelCell_size"]
tecs.remove(drop_tec)
for tec in tecs:
    data_f[tec.replace("size", "installed")] = data_f[tec].apply(
        lambda x: 1 if x > 0.1 else 0
    )

# recode priority
data_f["Priority"] = data_f["Priority"].str.replace("0", "0-0")
data_f[["Major-Priority","Minor-Priority"]] = data_f["Priority"].str.split("-", expand=True)

# get all cases
data_f = data_f.set_index(["cy", "d", "ss", "os", "conv_cap", "conv_cost",
                    "emission_red"])

data_f['tecs installed'] = data_f[tecs].apply(
    lambda row: tuple(row.index[row >= 1]),
    axis=1
)

# get all cases
all_cases = data_f.groupby(["cy", "d", "ss", "os", "conv_cap", "conv_cost",
                    "emission_red"]).sum().index

priorities = pd.DataFrame(index=all_cases)
for case in priorities.index:
    df_case = data_f.loc[case,:]

    # highest prio:
    highest_prio = min(df_case["Major-Priority"])
    df_case = df_case[df_case["Major-Priority"] == highest_prio]

    # lowest cost:
    lowest_cost = min(df_case["total_npv"])
    df_case = df_case[df_case["total_npv"] == lowest_cost]

    priorities.loc[case, "most_preferred"] = df_case.loc[:,"tecs installed"].values[0]

priorities.reset_index(inplace=True)
unique_most_preferred = priorities['most_preferred'].unique()

priorities["Battery"] = priorities['most_preferred'].apply(
    lambda x: 1 if 'Storage_Battery_offshore_size' in x else 0
)



# Filter all
data_f = priorities[priorities["conv_cost"] == 50]
data_f["cost_only"] = np.where((data_f["emission_red"] == 1)
                               & (data_f["conv_cap"] == 1), 1, 0)
data_f["emission_reduction_only"] = np.where((data_f["emission_red"] == 1) &
                                             (data_f["conv_cap"] < 1), 1, 0)
data_f["capacity_low_only"] = np.where((data_f["emission_red"] < 1) &
                                             (data_f["conv_cap"] == 1), 1, 0)


# On all
independent_var = ["d", "ss", "os", "conv_cost", "emission_red", "conv_cap"]
predict_storage_decision_tree(data_f, independent_var, "Battery",  "all")


# Cost only
data_cost = data_f[
    (data_f["emission_red"] == 1) &
    (data_f["conv_cap"] == 1)
]
independent_var = ["d", "ss", "os", "conv_cost"]
predict_storage_decision_tree(data_cost, independent_var, "Battery", "cost")

# Reduced conv_cap
data_conv_cap = data_f[
    (data_f["emission_red"] == 1) &
    (data_f["conv_cap"] < 1)
]
independent_var = ["d", "ss", "os", "conv_cap", "conv_cost"]
predict_storage_decision_tree(data_cost, independent_var,"Battery",  "conv_cap")


# Reduced emission reduction
data_emissions = data_f[
    (data_f["emission_red"] < 1) &
    (data_f["conv_cap"] == 1)
]
independent_var = ["d", "ss", "os", "conv_cost", "emission_red"]
predict_storage_decision_tree(data_cost, independent_var, "Battery", "emissions")





features = data_f[["d", "ss", "os", "conv_cost", "emission_red", "conv_cap"]]
labels = data_f["Battery"]

(train_features, test_features,
 train_labels, test_labels) = train_test_split(features,
                                               labels,
                                               test_size = 0.25,
                                               random_state = 42)

# Random forest
depths = range(1, 12, 1)

for depth in depths:
    if fit == "Classifier":
        rf = RandomForestClassifier(n_estimators = 100, random_state = 42, max_depth=depth)
        # rf = DecisionTreeClassifier(max_depth=depth)
    else:
        rf = RandomForestRegressor(n_estimators = 100, random_state = 42)

    rf.fit(train_features, train_labels.ravel())
    predictions = rf.predict(test_features)
    errors = abs(test_labels - predictions)
    total_errors = np.sum(errors)
    accuracy = accuracy_score(test_labels, predictions)
    print(depth)
    print(accuracy)
    #
    #     tree.plot_tree(rf, feature_names=independent_var, proportion=True, filled=True)
    #
    #     plt.savefig("total_storage" + str(depth) +".jpg", dpi=400)
