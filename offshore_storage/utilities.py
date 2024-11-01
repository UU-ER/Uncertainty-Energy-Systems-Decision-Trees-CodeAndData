import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from pyomo.environ import Param

import pandas as pd
from pyomo import environ as pyo
from scipy.stats import qmc

import adopt_net0 as adopt


def run_model_from_sample_emission_reduction(input_data_path, features, periods,
                                             f_lock):

    # Copy data
    with tempfile.TemporaryDirectory() as tmpdir:
        print(tmpdir)
        new_data_path = Path(tmpdir + "/data")
        shutil.copytree(input_data_path, new_data_path)
        print("Copied to", new_data_path)

        features.loc[("global", "conv_cap")] = 1

        adapt_data_emission_reduction(new_data_path, features)

        optimize_emission_reduction(new_data_path, features, periods, f_lock)

def run_model_from_sample(input_data_path, features, periods, f_lock):

    # Copy data
    with tempfile.TemporaryDirectory() as tmpdir:
        print(tmpdir)
        new_data_path = Path(tmpdir + "/data")
        shutil.copytree(input_data_path, new_data_path)
        print("Copied to", new_data_path)

        adapt_data(new_data_path, features)

        optimize(new_data_path, features, periods, f_lock)


def optimize_emission_reduction(data_path, f, p, f_lock):

    m = adopt.ModelHub()
    if p:
        m.read_data(Path(data_path),
                    start_period=0,
                    end_period=p)
    else:
        m.read_data(Path(data_path))

    m.construct_model()
    m.construct_balances()

    if f.loc[("global","on_offshore_connection")] <= 0.5:
        m = restrict_bidirectional_electricity(m)

    if p:
        m.data.model_config["reporting"]["case_name"][
            "value"] = "TEST " + "run_" + str(f.name) + "BL"
    else:
        m.data.model_config["reporting"]["case_name"][
            "value"] = "run_" + str(f.name) + "BL"

    m.solve()
    with f_lock:
        m.write_results()

    baseline_size_pp = b_tec = m.model[m.info_solving_algorithms[
                "aggregation_model"]].periods["period1"].node_blocks[
                "onshore"].tech_blocks_active[
                "GasTurbine_simple_existing"].var_size.value
    baseline_emissions = m.model[m.info_solving_algorithms[
        "aggregation_model"]].var_emissions_net.value

    for em_red in [0, 0.5, 1]:
        for conv_cap in [0, 0.5, 1]:
            if (em_red != 1) | (conv_cap!=1):
                print(em_red, conv_cap)
                model = m.model[m.info_solving_algorithms["aggregation_model"]].periods[
                    "period1"]
                set_t_full = model.set_t_full

                # Adapt power plant size
                pp_size = baseline_size_pp * conv_cap
                b_tec = model.node_blocks[
                    "onshore"].tech_blocks_active[
                    "GasTurbine_simple_existing"]
                b_tec.var_output.setub(
                    pp_size)
                b_tec.var_input.setub(
                    pp_size / 0.58)

                def init_size_constraint(const, t):
                    return (
                            sum(
                                b_tec.var_output[t, car_output]
                                for car_output in b_tec.set_output_carriers
                            )
                            <= pp_size
                    )

                b_tec.del_component("const_size")
                b_tec.const_size = pyo.Constraint(
                    set_t_full, rule=init_size_constraint
                )

                # Set emission limit
                if model.find_component("const_emission_limit"):
                    model.del_component(model.const_emission_limit)
                model.const_emission_limit = pyo.Constraint(
                    expr=model.var_emissions_net <= em_red * em_red
                )

                if p:
                    m.data.model_config["reporting"]["case_name"][
                        "value"] = ("TEST " + "run_" + str(f.name)
                                    + "_ConvCap" + str(conv_cap)
                                    + "_EmRed" + str(em_red))
                else:
                    m.data.model_config["reporting"]["case_name"][
                        "value"] = ("run_" + str(f.name)
                                    + "ConvCap" + str(conv_cap)
                                    + "EmRed" + str(em_red))

                m.solve()
                with f_lock:
                    m.write_results()


def optimize(data_path, f, p, f_lock):

    m = adopt.ModelHub()
    if p:
        m.read_data(Path(data_path),
                    start_period=0,
                    end_period=p)
    else:
        m.read_data(Path(data_path))

    m.construct_model()
    m.construct_balances()

    if f.loc[("global","on_offshore_connection")] <= 0.5:
        m = restrict_bidirectional_electricity(m)

    if p:
        m.data.model_config["reporting"]["case_name"][
            "value"] = "TEST " + "run_" + str(f.name)
    else:
        m.data.model_config["reporting"]["case_name"][
            "value"] = "run_" + str(f.name)

    m.solve()
    with f_lock:
        m.write_results()


    all_tecs = get_all_tecs(m)

    tecs_installed = get_technology_sizes(m, all_tecs)

    tec_idx = 1
    for fix_tec in tecs_installed:
        for tec in tecs_installed:
            if tec in [fix_tec]:
                all_tecs[tec[0]][tec[1]] = True
            else:
                all_tecs[tec[0]][tec[1]] = False
        print(all_tecs)

        m = fix_technology_sizes_zero(m, all_tecs)
        if p:
            m.data.model_config["reporting"]["case_name"][
                "value"] = "TEST " + "run_" + str(f.name) + "_prio2-" + str(tec_idx)
        else:
            m.data.model_config["reporting"]["case_name"][
                "value"] = "run_" + str(f.name) + "_prio2-" + str(tec_idx)

        tec_idx +=1

        m.solve()
        with f_lock:
            m.write_results()

def adapt_data_emission_reduction(data_path, f):
    set_time_series(data_path,
                    round(f.loc[("global","cy")],0),
                    f.loc[("global","os")],
                    f.loc[("global","ss")],
                    f.loc[("global","conv_cost")],
                    f.loc[("global","value_h2")],
                    )

    set_distance_to_shore(data_path,
                          f.loc[("global","d")])

    set_conv_capacity(data_path,
                    f.loc[("global","conv_cap")],
                      f.loc[("global", "cy")],
                      f.loc[("global", "os")],
                      f.loc[("global", "ss")]
                      )

    set_tec_costs(data_path, f)
    set_h2_intake(data_path, f)

    set_netw_costs(data_path, f)

def adapt_data(data_path, f):

    set_time_series(data_path,
                    round(f.loc[("global","cy")],0),
                    f.loc[("global","os")],
                    f.loc[("global","ss")],
                    f.loc[("global","conv_cost")],
                    f.loc[("global","value_h2")],
                    )

    set_distance_to_shore(data_path,
                          f.loc[("global","d")])

    set_conv_capacity(data_path,
                    f.loc[("global","conv_cap")],
                      f.loc[("global", "cy")],
                      f.loc[("global", "os")],
                      f.loc[("global", "ss")]
                      )

    set_tec_costs(data_path, f)
    set_h2_intake(data_path, f)

    set_netw_costs(data_path, f)


def set_h2_intake(input_data_path, features):
    """
    Sets the h2 intake of the CCPP
    """
    tec_data_path = (input_data_path / "period1" / "node_data" / "onshore" /
                     "technology_data" / "GasTurbine_simple.json")
    with open(tec_data_path, "r") as json_file:
        tec_data = json.load(json_file)

    # h2 intake
    tec_data["Performance"]["max_input"]["hydrogen"] = features.loc[("global",
                                                                     "h2_intake")]

    with open(tec_data_path, "w") as json_file:
        json.dump(tec_data, json_file, indent=4)

def set_tec_costs(input_data_path, features):
    """
    Sets the technology costs
    """
    for node in ["onshore", "offshore"]:
        tec_data_path = (input_data_path / "period1" / "node_data" / node /
                         "technology_data")
        for tec in features.index:
            if os.path.exists(tec_data_path / Path(tec[0] + ".json")):
                with open(tec_data_path/ Path(tec[0] + ".json"), "r") as json_file:
                    tec_data = json.load(json_file)

                # Capex
                new_capex = tec_data["Economics"]["unit_CAPEX"]*features.loc[(
                    tec[0], "unit_capex")]
                tec_data["Economics"]["unit_CAPEX"] = new_capex

                if "Flexibility" in tec_data:
                    new_charge_capex = tec_data["Flexibility"][
                        "capex_charging_power"] *features.loc[(
                    tec[0], "capex_charging_power")]
                    tec_data["Flexibility"]["capex_charging_power"] = new_charge_capex

                with open(tec_data_path/ Path(tec[0] + ".json"), "w") as json_file:
                    json.dump(tec_data, json_file, indent=4)

def set_netw_costs(input_data_path, features):
    """
    Sets the technology costs
    """
    netw_data_path = (input_data_path / "period1" / "network_data")
    for netw in features.index:
        if os.path.exists(netw_data_path / Path(netw[0] + ".json")):
            with open(netw_data_path/ Path(netw[0] + ".json"), "r") as json_file:
                netw_data = json.load(json_file)

            # Capex
            for gam in ["gamma1", "gamma2", "gamma3", "gamma4"]:
                netw_data["Economics"][gam] = netw_data["Economics"][gam]*features.loc[(
                    netw[0], "gamma")]

            with open(netw_data_path/ Path(netw[0] + ".json"), "w") as json_file:
                json.dump(netw_data, json_file, indent=4)

def restrict_bidirectional_electricity(model):
    m = model.model[model.info_solving_algorithms["aggregation_model"]].periods["period1"]
    b_arc = m.network_block["electricityOffshore"].arc_block["onshore","offshore"]
    set_t_full = m.set_t_full

    def init_flow_zero(const, t):
        return 0 == b_arc.var_flow[t]
    b_arc.const_flow_zero = pyo.Constraint(set_t_full, rule=init_flow_zero)

    return model

def set_conv_capacity(input_data_path, conv_cap, cy, f_offshore, f_self_sufficiency, f_demand=0.2):
    """
    Sets the conversion capacity
    """

    demand, p_onshore, p_offshore = determine_time_series(f_demand, f_offshore,
                                                          f_self_sufficiency, cy)

    with open(
            input_data_path / "period1" / "node_data" / "onshore" / "Technologies.json",
            "r") as json_file:
        technologies = json.load(json_file)
    technologies["existing"] = {"GasTurbine_simple": max(demand)*conv_cap}
    with open(
            input_data_path / "period1" / "node_data" / "onshore" / "Technologies.json",
            "w") as json_file:
        json.dump(technologies, json_file, indent=4)

def set_distance_to_shore(input_data_path, d):
    """
    Set the following value in the input data:

    - Distance to shore for H2 and electricity
    """
    for netw in ["electricityOffshore", "hydrogenOffshore"]:
        distance = pd.read_csv(
            input_data_path / "period1" / "network_topology" / "new" /
            netw / "distance.csv",
            sep=";", index_col=0)
        distance.loc["onshore", "offshore"] = d
        distance.loc["offshore", "onshore"] = d
        distance.to_csv(
            input_data_path / "period1" / "network_topology" / "new" /
            netw / "distance.csv",
            sep=";")

def set_time_series(input_data_path, cy, f_offshore, f_self_sufficiency,
                    f_conv_cost, f_value_h2, f_demand=0.2):
    """
    Set the following value in the input data:

    - demand
    - generic production
    - max network size
    - gas imports
    - co2 cost
    - hydrogen exports
    """
    gas_price = f_conv_cost  # ERAA 2023
    co2_price = 113  # ERAA 2023
    h2_price = f_value_h2

    demand, p_onshore, p_offshore = determine_time_series(f_demand, f_offshore,
                                                          f_self_sufficiency, cy)

    # DEMAND, GENERIC PRODUCTION
    adopt.fill_carrier_data(input_data_path, p_onshore, ["Generic production"],
                            ["electricity"], ["onshore"], ["period1"])
    adopt.fill_carrier_data(input_data_path, p_offshore, ["Generic production"],
                            ["electricity"], ["offshore"], ["period1"])
    adopt.fill_carrier_data(input_data_path, demand, ["Demand"],
                            ["electricity"], ["onshore"], ["period1"])


    # NETWORK MAX SIZE
    for netw in ["electricityOffshore", "hydrogenOffshore"]:
        size = pd.read_csv(
            input_data_path / "period1" / "network_topology" / "new" /
            netw / "size_max_arcs.csv",
            sep=";", index_col=0)
        size.loc["onshore", "offshore"] = max(p_offshore) * 1.1
        size.loc["offshore", "onshore"] = max(p_offshore) * 1.1
        size.to_csv(
            input_data_path / "period1" / "network_topology" / "new" /
            netw / "size_max_arcs.csv",
            sep=";")

    # GAS IMPORTS
    adopt.fill_carrier_data(input_data_path, max(demand) * 2, ["Import limit"],
                            ["gas"], ["onshore"], ["period1"])
    adopt.fill_carrier_data(input_data_path, gas_price, ["Import price"],
                            ["gas"], ["onshore"], ["period1"])

    # Hydrogen Export
    hydrogen_export_limit = max(demand) * 2
    adopt.fill_carrier_data(input_data_path, hydrogen_export_limit, ["Export limit"],
                            ["hydrogen"], ["onshore"], ["period1"])
    adopt.fill_carrier_data(input_data_path, h2_price, ["Export price"],
                            ["hydrogen"], ["onshore"], ["period1"])

    # CO2 COST
    carbon_cost_path = (input_data_path / "period1" / "node_data" / "onshore" /
                        "CarbonCost.csv")
    carbon_cost_template = pd.read_csv(carbon_cost_path, sep=';', index_col=0, header=0)
    carbon_cost_template['price'] = co2_price
    carbon_cost_template = carbon_cost_template.reset_index()
    carbon_cost_template.to_csv(carbon_cost_path, sep=';', index=False)











def determine_time_series(f_demand, f_offshore, f_self_sufficiency, cy):
    cap_pv = 215002
    cap_wind_onshore = 115000
    s_pv = cap_pv / (cap_pv + cap_wind_onshore)
    s_wind = cap_wind_onshore / (cap_pv + cap_wind_onshore)

    cf_pv = pd.read_csv("./offshore_storage/data/capacity_factors/DE_Solar2030.csv",
                        sep=",")
    cf_wind_onshore = pd.read_csv(
        "./offshore_storage/data/capacity_factors/DE_Wind_onshore2030.csv",
        sep=",")
    cf_wind_offshore = pd.read_csv(
        "./offshore_storage/data/capacity_factors/DE_Wind_offshore2030.csv",
        sep=",")


    demand = pd.read_csv("./offshore_storage/data/demand/DE_Demand2030.csv", sep=";")
    demand_cy = demand[str(int(cy))] * f_demand
    cf_pv = cf_pv[str(int(cy))]
    cf_wind_onshore = cf_wind_onshore[str(int(cy))]
    cf_wind_offshore = cf_wind_offshore[str(int(cy))]

    annual_demand = sum(demand_cy)

    e_offshore = sum(cf_wind_offshore)
    e_onshore = sum(cf_wind_onshore) * s_wind + sum(cf_pv) * s_pv

    # capacity required for 1MWh annual generation onshore/offshore
    c_offshore = 1 / e_offshore * annual_demand * f_offshore * f_self_sufficiency
    c_onshore = 1 / e_onshore * annual_demand * (1 - f_offshore) * f_self_sufficiency

    # generation profiles
    p_offshore = c_offshore * cf_wind_offshore
    p_onshore = c_onshore * (cf_wind_onshore * s_wind + cf_pv * s_pv)

    return demand_cy, p_onshore, p_offshore


def set_data_baseline(input_data_path, cy, distance, f_offshore, f_self_sufficiency):
    gas_price = 26.78  # ERAA 2023
    co2_price = 113  # ERAA 2023
    f_demand = 0.2
    # hydrogen_price = gas_price + co2_price * 0.18
    #
    # # DEMAND AND RE GENERATION
    demand, p_onshore, p_offshore = determine_time_series(f_demand, f_offshore,
                                                          f_self_sufficiency, cy)

    adopt.fill_carrier_data(input_data_path, p_onshore, ["Generic production"],
                            ["electricity"], ["onshore"], ["period1"])
    adopt.fill_carrier_data(input_data_path, p_offshore, ["Generic production"],
                            ["electricity"], ["offshore"], ["period1"])
    adopt.fill_carrier_data(input_data_path, demand, ["Demand"],
                            ["electricity"], ["onshore"], ["period1"])
    #
    # POWER PLANT SIZE
    with open(
            input_data_path / "period1" / "node_data" / "onshore" / "Technologies.json",
            "r") as json_file:
        technologies = json.load(json_file)
    technologies["existing"] = {"GasTurbine_simple": max(demand)*2}
    with open(
            input_data_path / "period1" / "node_data" / "onshore" / "Technologies.json",
            "w") as json_file:
        json.dump(technologies, json_file, indent=4)

    # NETWORK MAX SIZE
    size = pd.read_csv(
        input_data_path / "period1" / "network_topology" / "new" /
        "electricityOffshore" / "size_max_arcs.csv",
        sep=";", index_col=0)
    size.loc["onshore", "offshore"] = max(p_offshore) * 1.1
    size.loc["offshore", "onshore"] = max(p_offshore) * 1.1
    size.to_csv(
        input_data_path / "period1" / "network_topology" / "new" /
        "electricityOffshore" / "size_max_arcs.csv",
        sep=";")

    # NETWORK DISTANCE
    size = pd.read_csv(
        input_data_path / "period1" / "network_topology" / "new" /
        "electricityOffshore" / "distance.csv",
        sep=";", index_col=0)
    size.loc["onshore", "offshore"] = distance
    size.loc["offshore", "onshore"] = distance
    size.to_csv(
        input_data_path / "period1" / "network_topology" / "new" /
        "electricityOffshore" / "distance.csv",
        sep=";")

    # GAS IMPORTS
    adopt.fill_carrier_data(input_data_path, max(demand) * 2, ["Import limit"],
                            ["gas"], ["onshore"], ["period1"])
    adopt.fill_carrier_data(input_data_path, gas_price, ["Import price"],
                            ["gas"], ["onshore"], ["period1"])

    # CO2 COST
    carbon_cost_path = (input_data_path / "period1" / "node_data" / "onshore" /
                        "CarbonCost.csv")
    carbon_cost_template = pd.read_csv(carbon_cost_path, sep=';', index_col=0, header=0)
    carbon_cost_template['price'] = co2_price
    carbon_cost_template = carbon_cost_template.reset_index()
    carbon_cost_template.to_csv(carbon_cost_path, sep=';', index=False)


def adapt_conversion_costs(m, conv_cost):
    model = m.model[m.info_solving_algorithms["aggregation_model"]].periods["period1"]
    set_t_full = model.set_t_full

    m.data.time_series["full"][("period1", "onshore", "CarrierData",
                                "gas", "Import price")] = conv_cost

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

    b_node = model.node_blocks["onshore"]
    b_node.del_component('para_import_price')
    b_node.del_component('para_import_price_index')

    b_node.para_import_price = create_carrier_parameter("onshore",
                                                        "Import price")

    m._monte_carlo_import_constraints()

    return m

def adapt_emission_lim(m, emission_limit):
    model = m.model[m.info_solving_algorithms["aggregation_model"]].periods["period1"]

    if model.find_component("const_emission_limit"):
        model.del_component(model.const_emission_limit)
    model.const_emission_limit = pyo.Constraint(
        expr=model.var_emissions_net <= emission_limit
    )

    return m

def adapt_conv_cap(m, conv_cap):
    model = m.model[m.info_solving_algorithms["aggregation_model"]].periods["period1"]
    set_t_full = model.set_t_full

    # Adapt generic production onshore/offshore
    time_steps = len(m.data.time_series["full"][("period1", "onshore", "CarrierData",
                                                 "electricity", "Generic production")])
    demand = m.data.time_series["full"][("period1", "onshore", "CarrierData",
                                                 "electricity", "Demand")]

    pp_size = max(demand.to_list()[0:time_steps]) * conv_cap
    b_tec = m.model[m.info_solving_algorithms[
        "aggregation_model"]].periods["period1"].node_blocks["onshore"].tech_blocks_active[
        "GasTurbine_simple_existing"]
    b_tec.var_output.setub(
            pp_size)
    b_tec.var_input.setub(
            pp_size/0.58)

    def init_size_constraint(const, t):
        return (
            sum(
                b_tec.var_output[t, car_output]
                for car_output in b_tec.set_output_carriers
            )
            <= pp_size
    )

    b_tec.del_component("const_size")
    b_tec.const_size = pyo.Constraint(
        set_t_full, rule=init_size_constraint
    )

    return m

def get_all_tecs(m):
    all_tecs = {}
    for node in m.model[m.info_solving_algorithms[
        "aggregation_model"]].periods["period1"].node_blocks:
        b_node = m.model[m.info_solving_algorithms[
            "aggregation_model"]].periods["period1"].node_blocks[node]
        all_tecs[node] = {}
        for tec in b_node.tech_blocks_active:
            b_tec =  b_node.tech_blocks_active[tec]
            if not isinstance(b_tec.var_size, Param):
                all_tecs[node][tec] = True

    return all_tecs


def fix_technology_sizes_zero(m, all_tecs):

    for node in all_tecs.keys():
        for tec in all_tecs[node].keys():
            if all_tecs[node][tec]:
                m.model[m.info_solving_algorithms[
                    "aggregation_model"]].periods["period1"].node_blocks[
                    node].tech_blocks_active[tec].var_size.fix(0)
            else:
                m.model[m.info_solving_algorithms[
                    "aggregation_model"]].periods["period1"].node_blocks[
                    node].tech_blocks_active[tec].var_size.unfix()

    return m

def get_technology_sizes(m, tecs):
    tec_sizes = {}

    for node in tecs.keys():
        b_node = m.model[m.info_solving_algorithms[
        "aggregation_model"]].periods["period1"].node_blocks[node]
        for tec in tecs[node].keys():
            if b_node.tech_blocks_active[tec].var_size.value >= 0.1:
                tec_sizes[(node, tec)] = True


    return tec_sizes


def sample(n_samples, t, file_name, path_ranges):
    ranges = pd.read_excel(path_ranges)
    ranges = ranges.set_index(["Var_type", "Var"])

    var_names = ranges.index

    lb = ranges["min"].to_list()
    ub = ranges["max"].to_list()

    sampler = qmc.LatinHypercube(d=len(ranges))
    sample = sampler.random(n=n_samples)

    sample_scaled = qmc.scale(sample, lb, ub)

    sample_scaled = pd.DataFrame(sample_scaled)
    sample_scaled.columns = var_names

    save_path = "./offshore_storage/data/"+ file_name + t + ".csv"

    sample_scaled.to_csv(save_path)

    return Path(save_path)
