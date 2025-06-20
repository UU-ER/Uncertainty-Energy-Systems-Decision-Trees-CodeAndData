import pandas as pd
from pathlib import  Path
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
import matplotlib.pyplot as plt

# Path
root = Path("//Soliscom.uu.nl/geo/USERS/StaffUsers/6574114/EhubResults/StorageOffshore"
         "/Results/")
dir = root / "Summary_processed.xlsx"

# storage_cols = ["Storage_Battery_size", "Electrolyzer_offshore_size",
#  "Storage_OffshorePumpedHydro_size",
#  "Storage_Battery_offshore_size", "Storage_CAES_size", "Storage_H2_Cavern_size",
#  "Electrolyzer_size", "FuelCell_size"]
storage_cols = ["Storage_Battery_size", "Electrolyzer_offshore_size",
 "Storage_OffshorePumpedHydro_size",
 "Storage_Battery_offshore_size", "Storage_H2_Cavern_size",
 "Electrolyzer_size", "FuelCell_size"]

dependent_var = ["total_storage"]
independent_var = ["cy", "d", "ss", "os", "conv_cap", "conv_cost", "emission_red"]

depths = [1,2,3,4,5,6]

for depth in depths:
    # Read data
    data = pd.read_excel(dir)

    data["total_storage"] = data[storage_cols].sum(axis = 1)

    # Select only vars of interest
    data_f = data[independent_var + dependent_var + ["Priority"]]

    # Drop baseline
    data_f.dropna(subset=["Priority"],inplace=True)
    # Code to be binary
    data_f.loc[:, "total_storage"] = data_f["total_storage"].apply(
        lambda x: 1 if x > 0.1 else 0
    )


    # Filter prio 0
    # data_f = data_f[data_f["Priority"]==0]

    # Make decision tree
    X = data_f[independent_var]
    y = data_f[dependent_var]

    dtree = DecisionTreeClassifier(max_depth=depth)
    dtree = dtree.fit(X, y)

    tree.plot_tree(dtree, feature_names=independent_var, proportion=True, filled=True)

    plt.savefig("total_storage" + str(depth) +".jpg", dpi=400)