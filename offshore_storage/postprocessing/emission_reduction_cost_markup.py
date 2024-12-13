import pandas as pd
from pathlib import  Path

dir_bl = (r"\\ad.geo.uu.nl\Users\StaffUsers\6574114\EhubResults\StorageOffshore"
          r"\Results_HighTRL_cys_corrected_em_full_sample\Summary_processed.xlsx")
dir_em = (r"\\ad.geo.uu.nl\Users\StaffUsers\6574114\EhubResults\StorageOffshore"
          r"\Results_HighTRL_cys_emission_reduction\Summary_processed.xlsx")
results_dir = Path("C:/Users/6574114/OneDrive - Universiteit Utrecht/Offshore "
                   "Storage_Full Paper/Results/all_cys/20241112")
def load_data(dir, dataset_name):
    data = pd.read_excel(dir, index_col=0)
    data = data.set_index(["run"])
    data.columns = pd.MultiIndex.from_tuples(
        [(dataset_name, col) for col in data.columns],
        names=['Dataset', 'Var'])
    return data

data_bl = load_data(dir_bl, "Baseline")
data_bl = data_bl[data_bl[("Baseline", "Priority")] == "1"]

data_em = load_data(dir_em, "Emission_reduction")

data = pd.merge(data_bl, data_em, left_index=True, right_index=True)
data[("Difference", "Cost")] = data["Emission_reduction"]["total_npv"] - data[
    "Baseline"]["total_npv"]
data.to_excel(results_dir / "Emission_Reduction.xlsx")

