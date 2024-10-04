import pandas as pd
from pathlib import  Path
import h5py
from adopt_net0 import extract_datasets_from_h5group, extract_dataset_from_h5

# Emission or Capex
case = "Costs"

# Path
if case == "Costs":
    root = Path("//ad.geo.uu.nl/Users/StaffUsers/6574114/EhubResults/StorageOffshore"
         "/Economics_Storage_nocaes/")
else:
    root = Path("//ad.geo.uu.nl/Users/StaffUsers/6574114/EhubResults/StorageOffshore"
                "/Emissions/")

dir = root / "Summary.xlsx"
dir_processed = root / "Summary_processed.xlsx"
def add_prefix_to_keys(dictionary, prefix):
    new_dict = {}
    for key, value in dictionary.items():
        new_key = prefix + key
        new_dict[new_key] = value
    return new_dict


df = pd.read_excel(dir)

# df['Node'] = df['time_stamp'].apply(lambda x: map_timestamp(x, 0))
# df['Technology'] = df['time_stamp'].apply(lambda x: map_timestamp(x, 1))
df['cy'] = df['case'].str.extract(r'_cy(\d+\.?\d*)').astype(float)
df['d'] = df['case'].str.extract(r'_d(\d+\.?\d*)').astype(float)
df['ss'] = df['case'].str.extract(r'_ss(\d+\.?\d*)').astype(float)
df['os'] = df['case'].str.extract(r'_os(\d+\.?\d*)').astype(float)
df['conv_cap'] = df['case'].str.extract(r'_conv_cap(\d+\.?\d*)').astype(float)
df['conv_cost'] = df['case'].str.extract(r'_conv_cost(\d+\.?\d*)').astype(float)

# IMPORTS AND CURTAILMENT
# max_re = pd.read_csv('C:/Users/6574114/PycharmProjects/PyHubProductive/mes_north_sea/clean_data/production_profiles_re/production_profiles_re.csv', index_col=0, header=[0,1])
# max_re = max_re.loc[:, (slice(None), 'total')].sum()
# max_re.reset_index(level=1, drop=True, inplace=True)

# # Get nodes and carriers
# with h5py.File(
#     df.loc[df['Case'] == 'Baseline', 'time_stamp'].values[0] + '/optimization_results.h5',
#     'r') as hdf_file:
#     nodes = extract_dataset_from_h5(hdf_file["topology/nodes"])
#     carriers = extract_dataset_from_h5(hdf_file["topology/carriers"])
#

# Calculate Imports and Curtailment
# imports_dict = {}
# export_dict = {}
# generic_production_dict = {}
curtailment_dict_tot = {}
curtailment_dict_frac = {}
tec_output_el_dict = {}
tec_output_h2_dict = {}
demand_dict = {}
netw_dict = {}
tec_dict_e = {}
tec_dict_c = {}
tec_dict_d = {}
for idx, row in df.iterrows():
    case_path = df.loc[idx, "time_stamp"]

    print(case_path)
    # Read data
    with h5py.File(case_path + '/optimization_results.h5', 'r') as hdf_file:
        df_case = extract_datasets_from_h5group(hdf_file["operation/energy_balance"])
    df_case = pd.DataFrame(df_case)
    df_case = df_case.sum()

    # Demand
    demand_df = df_case.loc[:, :, 'electricity', 'demand']
    prefixed_dict = {}
    prefixed_dict['demand'] = demand_df.sum()
    demand_dict[case_path] = prefixed_dict

    # Curtailment
    max_re = demand_df.sum() * row["ss"]
    generic_production_df = df_case.loc[:, :, 'electricity', 'generic_production']
    curtailment = max_re - generic_production_df.sum()
    prefixed_dict = {}
    prefixed_dict['curtailment_total'] = curtailment
    curtailment_dict_tot[case_path] = prefixed_dict

    prefixed_dict = {}
    prefixed_dict['curtailment_fraction'] = curtailment / max_re
    curtailment_dict_frac[case_path] = prefixed_dict

    # # Imports
    # imports_df = df_case.loc[:, 'electricity', 'import']
    # prefixed_dict = add_prefix_to_keys(imports_df.to_dict(), 'import_')
    # prefixed_dict['import_total'] = imports_df.sum()
    # imports_dict[case_path] = prefixed_dict
    #
    # # Exports
    # export_df = df_case.loc[:, 'hydrogen', 'export']
    # prefixed_dict = add_prefix_to_keys(export_df.to_dict(), 'export_')
    # prefixed_dict['export_total'] = export_df.sum()
    # export_dict[case_path] = prefixed_dict
    #
    # Technology operation
    with h5py.File(case_path + '/optimization_results.h5', 'r') as hdf_file:
        df_case = extract_datasets_from_h5group(hdf_file["operation/technology_operation"])
    df_case = pd.DataFrame(df_case)
    df_case = df_case.sum()
    tec_output_el = df_case.loc[:, :, :, 'electricity_output']
    tec_output_el = tec_output_el.groupby(level=2).sum()
    tec_output_el_dict[case_path] = tec_output_el.to_dict()
    tec_output_h2 = df_case.loc[:, :, :, 'hydrogen_output']
    tec_output_h2 = tec_output_h2.groupby(level=2).sum()
    tec_output_h2_dict[case_path] = tec_output_h2.to_dict()

    # Network Sizes
    with h5py.File(case_path + '/optimization_results.h5', 'r') as hdf_file:
        df_case = extract_datasets_from_h5group(hdf_file["design/networks"])
    df_case = pd.DataFrame(df_case)
    df_case = df_case.T
    df_sizes = df_case.groupby(level=[1, 3]).sum()
    netw_s = {}
    networks = list(set(df_case.index.get_level_values(1)))
    for netw in networks:
        netw_s[netw] = df_sizes.loc[(netw, "size")].values[0]/2
    netw_dict[case_path] = netw_s
    #
    # Technology sizes
    with h5py.File(case_path + '/optimization_results.h5', 'r') as hdf_file:
        df_case = extract_datasets_from_h5group(hdf_file["design/nodes"])
    df_case = pd.DataFrame(df_case)
    df_case = df_case.T
    df_sizes = df_case.groupby(level=[2, 3]).sum()
    tec_e = {}
    tec_c = {}
    tec_d = {}
    technologies = list(set(df_case.index.get_level_values(2)))
    for tec in technologies:
        tec_e[tec + "_size"] = df_sizes.loc[(tec, "size")].values[0]
        # try:
        #     tec_c[tec + "_cap_charge"] = df_sizes.loc[(tec, "capacity_charge")].values[0]
        #     tec_d[tec + "_cap_discharge"] = df_sizes.loc[(tec,
        #                                               "capacity_discharge")].values[0]
        # except KeyError:
        #     pass
    tec_dict_e[case_path] = tec_e
    # tec_dict_c[case_path] = tec_c
    # tec_dict_d[case_path] = tec_d

# Merge all
# generic_production_all = pd.DataFrame.from_dict(generic_production_dict, orient='index')
curtailment_tot = pd.DataFrame.from_dict(curtailment_dict_tot, orient='index')
curtailment_frac = pd.DataFrame.from_dict(curtailment_dict_frac, orient='index')
tec_output_el = pd.DataFrame.from_dict(tec_output_el_dict, orient='index')
tec_output_h2 = pd.DataFrame.from_dict(tec_output_h2_dict, orient='index')
netw_all = pd.DataFrame.from_dict(netw_dict, orient='index')
tec_e = pd.DataFrame.from_dict(tec_dict_e, orient='index')
# tec_c = pd.DataFrame.from_dict(tec_dict_c, orient='index')
# tec_d = pd.DataFrame.from_dict(tec_dict_d, orient='index')
demand_all = pd.DataFrame.from_dict(demand_dict, orient='index')

df = df.set_index('time_stamp')
df_appended = pd.merge(df, curtailment_tot, right_index=True, left_index=True)
df_appended = pd.merge(df_appended, curtailment_frac, right_index=True, left_index=True)
df_appended = pd.merge(df_appended, tec_output_el, right_index=True, left_index=True)
df_appended = pd.merge(df_appended, tec_output_h2, right_index=True, left_index=True)
df_appended = pd.merge(df_appended, netw_all, right_index=True, left_index=True)
df_appended = pd.merge(df_appended, tec_e, right_index=True, left_index=True)
# df_appended = pd.merge(df_appended, tec_c, right_index=True, left_index=True)
# df_appended = pd.merge(df_appended, tec_d, right_index=True, left_index=True)
df_appended = pd.merge(df_appended, demand_all, right_index=True, left_index=True)

df_appended.to_excel(dir_processed, merge_cells=False)
# df = df.set_index(['Case', 'Subcase'])
# df.to_excel(dir_processed, merge_cells=False)


