import pandas as pd
from pathlib import  Path
import h5py
from adopt_net0 import extract_datasets_from_h5group, extract_dataset_from_h5
from concurrent.futures import ThreadPoolExecutor, as_completed
import os

# Path
root = Path("//ad.geo.uu.nl/Users/StaffUsers/6574114/EhubResults/StorageOffshore"
         "/20241112_Results_h2_market/")


dir = root / "Summary.xlsx"
dir_processed = root / "Summary_processed.xlsx"
for filename in os.listdir(root):
    if filename.startswith("DataSample"):
        dir_sample = root / filename
        break

def add_prefix_to_keys(dictionary, prefix):
    new_dict = {}
    for key, value in dictionary.items():
        new_key = prefix + key
        new_dict[new_key] = value
    return new_dict


def process_case(case_path, row):
    print(case_path)
    # Initialize dictionaries for this case
    demand_dict = {}
    export_dict = {}
    curtailment_dict_tot = {}
    curtailment_dict_frac = {}
    tec_output_el_dict = {}
    tec_output_h2_dict = {}
    netw_dict = {}
    tec_dict_e = {}
    tec_dict_c = {}
    tec_dict_d = {}

    # Read data
    with h5py.File(case_path + "/optimization_results.h5", "r") as hdf_file:
        df_case = extract_datasets_from_h5group(hdf_file["operation/energy_balance"])
    df_case = pd.DataFrame(df_case).sum()

    # Demand
    demand_df = df_case.loc[:, :, "electricity", "demand"]
    demand_dict[case_path] = {"demand": demand_df.sum()}

    # Export
    export_df = df_case.loc[:, :, "hydrogen", "export"]
    export_dict[case_path] = {"h2_export": export_df.sum()}

    # Curtailment
    max_re = demand_df.sum() * row[("global", "ss")]
    generic_production_df = df_case.loc[:, :, "electricity", "generic_production"]
    curtailment = max_re - generic_production_df.sum()
    curtailment_dict_tot[case_path] = {"curtailment_total": curtailment}
    curtailment_dict_frac[case_path] = {"curtailment_fraction": curtailment / max_re}

    # Technology operation
    with h5py.File(case_path + "/optimization_results.h5", "r") as hdf_file:
        df_case = extract_datasets_from_h5group(
            hdf_file["operation/technology_operation"])
    df_case = pd.DataFrame(df_case).sum()
    tec_output_el_dict[case_path] = df_case.loc[:, :, :, "electricity_output"].groupby(
        level=2).sum().to_dict()

    try:
        tec_output_h2_dict[case_path] = df_case.loc[:, :, :, "hydrogen_output"].groupby(
            level=2).sum().to_dict()
    except KeyError:
        pass

    # Network Sizes
    with h5py.File(case_path + "/optimization_results.h5", "r") as hdf_file:
        df_case = extract_datasets_from_h5group(hdf_file["design/networks"])
    df_case = pd.DataFrame(df_case).T
    df_sizes = df_case.groupby(level=[1, 3]).sum()

    netw_s = {}
    for netw in set(df_case.index.get_level_values(1)):
        if netw.contains("electricity"):
            factor = 2
        else:
            factor = 1

        netw_s[netw] = df_sizes.loc[(netw, "size")].values[0] / factor
    netw_dict[case_path] = netw_s

    # Technology sizes
    with h5py.File(case_path + "/optimization_results.h5", "r") as hdf_file:
        df_case = extract_datasets_from_h5group(hdf_file["design/nodes"])
    df_case = pd.DataFrame(df_case).T
    df_sizes = df_case.groupby(level=[2, 3]).sum()
    tec_e, tec_c, tec_d = {}, {}, {}
    technologies = set(df_case.index.get_level_values(2))
    for tec in technologies:
        tec_e[tec + "_size"] = df_sizes.loc[(tec, "size")].values[0]
        try:
            tec_c[tec + "_cap_charge"] = df_sizes.loc[(tec, "capacity_charge")].values[
                0]
            tec_d[tec + "_cap_discharge"] = \
            df_sizes.loc[(tec, "capacity_discharge")].values[0]
        except KeyError:
            pass
    tec_dict_e[case_path] = tec_e
    tec_dict_c[case_path] = tec_c
    tec_dict_d[case_path] = tec_d

    return {
        "demand": demand_dict,
        "h2_export": export_dict,
        "curtailment_total": curtailment_dict_tot,
        "curtailment_fraction": curtailment_dict_frac,
        "tec_output_el": tec_output_el_dict,
        "tec_output_h2": tec_output_h2_dict,
        "netw_sizes": netw_dict,
        "tec_sizes_e": tec_dict_e,
        "tec_sizes_c": tec_dict_c,
        "tec_sizes_d": tec_dict_d,
    }


# Main processing
df = pd.read_excel(dir)
df["run"] = df["case"].str.extract(r"run_(\d+)").astype(int)
if "ConvCap" in df["case"].to_string():
    df["ConvCap"] = df["case"].str.extract(r"ConvCap(\d+(?:\.\d+)?)").fillna(1)
    df["EmissionTarget"] = df["case"].str.extract(r"EmRed(\d+(?:\.\d+)?)").fillna(1)


# remove what has been processed already
if os.path.isfile(dir_processed):
    df_processed = pd.read_excel(dir_processed, index_col=0)
else:
    df_processed = pd.DataFrame()
processed_cases = list(df_processed.index)
df = df[~df["time_stamp"].isin(processed_cases)]

# Get sample
df_sample = pd.read_csv(dir_sample, header=[0,1])
df_sample = df_sample.reset_index()
df_sample.columns = df_sample.columns.to_flat_index()

df = df.merge(df_sample, left_on="run",right_index=True)

# df=df[0:2]

curtailment_dict_tot = {}
curtailment_dict_frac = {}
tec_output_el_dict = {}
tec_output_h2_dict = {}
demand_dict = {}
export_dict = {}
netw_dict = {}
tec_dict_e = {}
tec_dict_c = {}
tec_dict_d = {}

with ThreadPoolExecutor() as executor:
    futures = {
        executor.submit(process_case, df.loc[idx, "time_stamp"], row): idx
        for idx, row in df.iterrows()
    }
    for future in as_completed(futures):
        result = future.result()
        idx = futures[future]

        # Update the main dictionaries
        demand_dict.update(result["demand"])
        export_dict.update(result["h2_export"])
        curtailment_dict_tot.update(result["curtailment_total"])
        curtailment_dict_frac.update(result["curtailment_fraction"])
        tec_output_el_dict.update(result["tec_output_el"])
        tec_output_h2_dict.update(result["tec_output_h2"])
        netw_dict.update(result["netw_sizes"])
        tec_dict_e.update(result["tec_sizes_e"])
        tec_dict_c.update(result["tec_sizes_c"])
        tec_dict_d.update(result["tec_sizes_d"])

# Merge all
# generic_production_all = pd.DataFrame.from_dict(generic_production_dict, orient="index")
curtailment_tot = pd.DataFrame.from_dict(curtailment_dict_tot, orient="index")
curtailment_frac = pd.DataFrame.from_dict(curtailment_dict_frac, orient="index")
tec_output_el = pd.DataFrame.from_dict(tec_output_el_dict, orient="index")
tec_output_h2 = pd.DataFrame.from_dict(tec_output_h2_dict, orient="index")
netw_all = pd.DataFrame.from_dict(netw_dict, orient="index")
tec_e = pd.DataFrame.from_dict(tec_dict_e, orient="index")
tec_c = pd.DataFrame.from_dict(tec_dict_c, orient="index")
tec_d = pd.DataFrame.from_dict(tec_dict_d, orient="index")
demand_all = pd.DataFrame.from_dict(demand_dict, orient="index")
export_all = pd.DataFrame.from_dict(export_dict, orient="index")

df = df.set_index("time_stamp")
df_appended = pd.merge(df, curtailment_tot, right_index=True, left_index=True)
df_appended = pd.merge(df_appended, curtailment_frac, right_index=True, left_index=True)
df_appended = pd.merge(df_appended, tec_output_el, right_index=True, left_index=True)
df_appended = pd.merge(df_appended, tec_output_h2, right_index=True, left_index=True, how="left")
df_appended = pd.merge(df_appended, netw_all, right_index=True, left_index=True, how="left")
df_appended = pd.merge(df_appended, tec_e, right_index=True, left_index=True, how="left")
df_appended = pd.merge(df_appended, tec_c, right_index=True, left_index=True, how="left")
df_appended = pd.merge(df_appended, tec_d, right_index=True, left_index=True, how="left")
df_appended = pd.merge(df_appended, demand_all, right_index=True, left_index=True, how="left")
df_appended = pd.merge(df_appended, export_all, right_index=True, left_index=True, how="left")

# Rename cols of features
data = df_appended.drop(columns=[('index', ''), ('Var_type', 'Var'),])
cols_renamed = {
("global", "ss"): "ss",
("global", "os"): "os",
("global", "d"): "d",
("global", "conv_cost"): "conv_cost",
("global", "conv_cap"): "conv_cap",
("global", "cy"): "cy",
("global", "value_h2"): "value_h2",
("global", "size_h2_market"): "size_h2_market",
("global", "on_offshore_connection"): "on_offshore_connection",
("global", "h2_intake"): "h2_intake",
("Storage_Battery", "unit_capex"): "Storage_Battery-unit_capex",
("Storage_Battery", "capex_charging_power"): "Storage_Battery-capex_charging_power",
("Electrolyzer_offshore", "unit_capex"): "Electrolyzer_offshore-unit_capex",
("Storage_Battery_offshore", "unit_capex"): "Storage_Battery_offshore-unit_capex",
("Storage_Battery_offshore", "capex_charging_power"): "Storage_Battery_offshore-capex_charging_power",
("Storage_H2_Cavern", "unit_capex"): "Storage_H2_Cavern-unit_capex",
("Storage_H2_Cavern", "capex_charging_power"): "Storage_H2_Cavern-capex_charging_power",
("Electrolyzer", "unit_capex"): "Electrolyzer-unit_capex",
("FuelCell", "unit_capex"): "FuelCell-unit_capex",
("electricityOffshore", "gamma"): "electricityOffshore-gamma",
("hydrogenOffshore", "gamma"): "hydrogenOffshore-gamma"
}
data = data.rename(columns=cols_renamed)
data = data[data["solver_status"]=="optimal"]

# Get if storage is installed
tecs = ["Storage_Battery_size",
"Electrolyzer_offshore_size",
"Storage_Battery_offshore_size",
"Storage_H2_Cavern_size",
"Electrolyzer_size",
"FuelCell_size"]
for tec in tecs:
    data[tec.replace("size", "installed")] = data[tec].apply(
        lambda x: 1 if x > 0.1 else 0
    )
data['tecs installed'] = data[tecs].apply(
    lambda row: tuple(row.index[row >= 1]),
    axis=1
)
# Get priorities
data["Priority"] = data["case"].str.split("prio").str[1]
data["Priority"] = data["Priority"].fillna("1")

# Aggregated labels
data["Offshore_storage"] = ((data['Storage_Battery_offshore_installed'] > 0)).astype(int)
data["Onshore_storage"] = data["Storage_Battery_installed"].apply(lambda x: 1 if x > 0.1 else 0)
data["Hydrogen_storage"] = ((data['Storage_H2_Cavern_installed'] > 0)).astype(int)
data["Hydrogen_export"] = ((data['cost_exports'] < -0.1)).astype(int)
data["Hydrogen_offshore"] = data["hydrogenOffshore"].apply(lambda x: 1 if x > 0.1 else 0)

# round ints
data["cy"] = round(data["cy"],0).astype(int)
data["on_offshore_connection"] = round(data["on_offshore_connection"],0).astype(int)

df_final = pd.concat([df_processed, data])

df_final.to_excel(dir_processed, merge_cells=False)
# data.to_excel(dir_processed, merge_cells=False)
# df = df.set_index(["Case", "Subcase"])
# df.to_excel(dir_processed, merge_cells=False)


