import os
from pathlib import Path


import matplotlib.pyplot as plt
import pandas as pd

# Specify the folder containing the files
folder_path = Path("C:/Users/6574114/OneDrive - Universiteit Utrecht/Offshore "
                "Storage_Full Paper/Results/all_cys/20241112/")
path_ranges = Path("C:/Users/6574114/PycharmProjects/PyHubProductive/offshore_storage"
                "/data/DataRanges_Sampling.xlsx")
results_dir = Path("C:/Users/6574114/OneDrive - Universiteit Utrecht/Offshore "
                   "Storage_Full Paper/Results/all_cys/20241112")

# List to store extracted strings
extracted_strings = []

# Open Data ranges
ranges = pd.read_excel(path_ranges, index_col=0)
ranges["Range"] = ranges["max"] - ranges["min"]

ranges["Var"] = ranges.index + "-" + ranges["Var"]

ranges["Var"] = ranges["Var"].str.replace('global-', '')
ranges["Var"] = ranges["Var"].str.replace('Storage_', '')
ranges["Var"] = ranges["Var"].str.replace('-capex_charging_power', '-cp')
ranges["Var"] = ranges["Var"].str.replace('-unit_capex', '-c')
ranges["Var"] = ranges["Var"].str.replace('-gamma', '-c')

#
#
#
#
# files = [file_name for file_name in os.listdir(folder_path) if file_name.startswith("OLS_results") and file_name.endswith(".xlsx")]
# files = [file for file in files if "_cap_discharge" not in file]
#
# # Determine the number of subplots needed
# num_files = len(files)
# cols = 2  # Number of columns in the subplot grid
# rows = (num_files + cols - 1) // cols  # Calculate rows dynamically
#
# fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows), constrained_layout=True)
# axes = axes.flatten()
#
#
# for i, file_name in enumerate(files):
#     tec_name = file_name[len("OLS_results"):-len(".xlsx")]
#     print(tec_name)
#
#
#     # Read the file
#     file_path = os.path.join(folder_path, file_name)
#     ols_coeff = pd.read_excel(file_path, index_col=0)
#
#     # Merge and calculate normalized coefficients
#     ols_coeff = pd.merge(
#         ols_coeff,
#         ranges[["Var", "Range"]],
#         left_index=True,
#         right_on=["Var"],
#         how="left"
#     )
#     ols_coeff["Coeff_norm"] = ols_coeff["Normalized coefficient"] * ols_coeff["Range"]
#     ols_coeff["SD_norm"] = ols_coeff["Normalized SD"] * ols_coeff["Range"]
#     ols_coeff["Coeff_norm_abs"] = abs(ols_coeff["Coeff_norm"])
#     ols_coeff = ols_coeff.sort_values(by="Coeff_norm_abs", ascending=True)
#
#     # Plot on the corresponding subplot
#     ax = axes[i]
#     ax.barh(ols_coeff["Var"], ols_coeff["Coeff_norm"], xerr=ols_coeff["SD_norm"], capsize=5)
#     ax.set_title(tec_name)
#     ax.set_xlim([-1,1])
#     ax.set_xlabel("")
#     ax.set_ylabel("")
#     ax.set_xticks([])
#     ax.set_yticks([])
#     ax.tick_params(axis='both', which='both', length=0)
#
#
#     print(ols_coeff)
#
#
# # Display the figure
# plt.suptitle("Normalized Coefficients for Each Technology", fontsize=16)
# plt.savefig(results_dir / "OLS_results_nolabels.svg")
#



files = [file_name for file_name in os.listdir(folder_path) if file_name.startswith(
    "cavern_fuel_cell_OLS_results") and file_name.endswith(".xlsx")]
files = [file for file in files if "_cap_discharge" not in file]

# Determine the number of subplots needed
num_files = len(files)
cols = 2  # Number of columns in the subplot grid
rows = (num_files + cols - 1) // cols  # Calculate rows dynamically

fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows), constrained_layout=True)
axes = axes.flatten()


for i, file_name in enumerate(files):
    tec_name = file_name[len("cavern_fuel_cell_OLS_results_"):-len(".xlsx")]
    print(tec_name)


    # Read the file
    file_path = os.path.join(folder_path, file_name)
    ols_coeff = pd.read_excel(file_path, index_col=0)

    # Merge and calculate normalized coefficients
    ols_coeff = pd.merge(
        ols_coeff,
        ranges[["Var", "Range"]],
        left_index=True,
        right_on=["Var"],
        how="left"
    )
    ols_coeff["Coeff_norm"] = ols_coeff["Normalized coefficient"] * ols_coeff["Range"]
    ols_coeff["SD_norm"] = ols_coeff["Normalized SD"] * ols_coeff["Range"]
    ols_coeff["Coeff_norm_abs"] = abs(ols_coeff["Coeff_norm"])
    ols_coeff = ols_coeff.sort_values(by="Coeff_norm_abs", ascending=True)

    # Plot on the corresponding subplot
    ax = axes[i]
    ax.barh(ols_coeff["Var"], ols_coeff["Coeff_norm"], xerr=ols_coeff["SD_norm"], capsize=5)
    ax.set_title(tec_name)
    ax.set_xlim([-1.5,1.5])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(axis='both', which='both', length=0)


    print(ols_coeff)


# Display the figure
plt.suptitle("Normalized Coefficients for Each Technology", fontsize=16)
plt.savefig(results_dir / "OLS_results_cavern_fuelcell_nolabels.svg")

