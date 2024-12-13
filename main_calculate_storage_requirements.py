import os
import pandas as pd
from pathlib import Path
import json
from pyomo import environ as pyo
import numpy as np
import h5py
import adopt_net0 as adopt
from adopt_net0.result_management.read_results import extract_datasets_from_h5group
import re
from adopt_net0.model_construction.construct_balances import construct_nodal_energybalance

if __name__ == '__main__':

    cases = Path("//ad.geo.uu.nl//Users//StaffUsers//6574114//EhubResults"
                 "//StorageOffshore//20241112_Results_h2_market//Summary_recoded.xlsx")
    result_path = Path("//ad.geo.uu.nl//Users//StaffUsers//6574114//EhubResults"
                 "//StorageOffshore//20241112_Results_h2_market_storage_requirements")
    input_data_path = Path("offshore_storage/model_calculate_storage_requirements")

    # Get cases
    cases_df = pd.read_excel(cases, header=[0,1], index_col=0)


    # Make results folders
    os.makedirs(result_path, exist_ok=True)

    with open(input_data_path / "ConfigModel.json", "r") as json_file:
        config = json.load(json_file)
    config["reporting"]["save_summary_path"]["value"] = result_path.absolute().as_posix()
    config["reporting"]["save_path"]["value"] = result_path.absolute().as_posix()
    with open(input_data_path / "ConfigModel.json", "w") as json_file:
        json.dump(config, json_file, indent=4)

    m = adopt.ModelHub()
    m.read_data(Path(input_data_path))
    m.construct_model()
    m.construct_balances()


    for _, f in cases_df.iterrows():
        print(f[("run_info", "result_path")])
        with (h5py.File(f[("run_info", "result_path")] + "/optimization_results.h5",
                       "r") as hdf_file):
            dct = extract_datasets_from_h5group(hdf_file["operation/energy_balance/period1/onshore/hydrogen"])
            df = pd.DataFrame(dct)

            h2_data = pd.DataFrame(df["export"])
            h2_data.columns = ["Generic production"]
            h2_data.loc[:, "Demand"] = h2_data["Generic production"].mean() * 0.99

            #Adapt model
            model = m.model[m.info_solving_algorithms["aggregation_model"]].periods[
                "period1"]
            set_t_full = model.set_t_full

            m.data.time_series["full"][("period1", "node1", "CarrierData",
                                        "hydrogen", "Demand")] = np.array(h2_data["Demand"])
            m.data.time_series["full"][("period1", "node1", "CarrierData",
                                        "hydrogen", "Generic production")] = np.array(h2_data["Generic production"])

            def create_carrier_parameter(node, key, par_mutable=False):
                # Convert to dict/list for performance
                ts = {}
                for car in b_node.set_carriers:
                    ts[car] = {}
                    ts[car][key] = m.data.time_series["full"]["period1"][node][
                        "CarrierData"][car][
                        key].to_list()

                def init_carrier_parameter(para, t, car):
                    """Rule initiating a carrier parameter"""
                    return ts[car][key][t - 1]

                parameter = pyo.Param(
                    set_t_full, b_node.set_carriers, rule=init_carrier_parameter,
                    mutable=par_mutable
                )
                return parameter


            b_node = model.node_blocks["node1"]
            b_node.del_component('para_demand')
            b_node.del_component('para_demand_index')
            b_node.del_component('para_production_profile')
            b_node.del_component('para_production_profile_index')
            b_node.del_component('const_generic_production')

            b_node.para_demand = create_carrier_parameter("node1",
                                                                "Demand")
            b_node.para_production_profile = create_carrier_parameter("node1",
                                                                "Generic production")


            def init_generic_production(const, t, car):
                return (
                        b_node.para_production_profile[t, car]
                        >= b_node.var_generic_production[t, car]
                )

            b_node.const_generic_production = pyo.Constraint(
                set_t_full, b_node.set_carriers, rule=init_generic_production
            )

            m.data.model_config["reporting"]["case_name"][
                "value"] = re.search(r"run_.*", str(f[("run_info", "result_path")])).group()

            model = m.model[m.info_solving_algorithms["aggregation_model"]]

            model.del_component("block_energybalance")
            model = construct_nodal_energybalance(model, m.data.model_config)
            m.solve()
