import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import pandas as pd
from pyomo import environ as pyo

import adopt_net0 as adopt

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

    set_netw_costs(data_path, f)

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

def run_model_from_sample(input_data_path, features, periods, f_lock):

    # Copy data
    with tempfile.TemporaryDirectory() as tmpdir:
        print(tmpdir)
        new_data_path = Path(tmpdir + "/data")
        shutil.copytree(input_data_path, new_data_path)
        print("Copied to", new_data_path)

        adapt_data(new_data_path, features)

        optimize(new_data_path, features, periods, f_lock)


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



def unfix_technology_sizes(m, tecs):
    for node in tecs.keys():
        for tec in tecs[node].keys():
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


def run_model(climate_year, distance, self_sufficiency, offshore_share, demand_s, f,
              data_path, test_p, f_lock):
    def run_prio(m, tecs_fixed):
        for node in all_tecs.keys():
            for tec in all_tecs[node].keys():
                if (node, tec) in tecs_fixed:
                    all_tecs[node][tec] = True
                else:
                    all_tecs[node][tec] = False

        m = fix_technology_sizes_zero(m, all_tecs)

        case_name = (prio_name +
                     "_cy" + str(climate_year) +
                     "_d" + str(distance) +
                     "_ss" + str(self_sufficiency) +
                     "_os" + str(offshore_share) +
                     "_conv_cost" + str(conv_cost) +
                     "_emission_red" + str(emission_red) +
                     "_conv_cap" + str(round(conv_cap,2))
                     )

        if test_p:
            m.data.model_config["reporting"]["case_name"][
                "value"] = "TEST " + case_name
        else:
            m.data.model_config["reporting"]["case_name"][
                "value"] = case_name

        m.solve()
        with f_lock:
            m.write_results()

        if m.solution.solver.termination_condition in [
            pyo.TerminationCondition.infeasibleOrUnbounded,
            pyo.TerminationCondition.infeasible,
            pyo.TerminationCondition.unbounded,
        ]:
            tecs_installed = {}
        else:
            tecs_installed = get_technology_sizes(m, all_tecs)

        return tecs_installed

    all_tecs = {}
    all_tecs["onshore"] = {"Electrolyzer": True,
                           "FuelCell": True,
                           "Storage_Battery": True,
                           "Storage_CAES": True,
                           "Storage_H2_Cavern": True}
    all_tecs["offshore"] = {"Electrolyzer_offshore": True,
                            "Storage_Battery_offshore": True,
                            "Storage_OffshorePumpedHydro": True}


    temp_folder_name = (
            "cy" + str(climate_year) +
            "_d" + str(distance) +
            "_ss" + str(self_sufficiency) +
            "_os" + str(offshore_share)
    )
    print(temp_folder_name)

    with tempfile.TemporaryDirectory() as tmpdir:
        print(tmpdir)
        temp_folder = os.path.join(tmpdir, temp_folder_name)
        shutil.copytree(data_path, temp_folder)
        print("Copied to", temp_folder)

        set_data_baseline(Path(temp_folder),
                          climate_year,
                          distance,
                          demand_s,
                          offshore_share,
                          self_sufficiency)

        m = adopt.ModelHub()
        if test_p:
            m.read_data(Path(temp_folder),
                        start_period=0,
                        end_period=test_p)
        else:
            m.read_data(Path(temp_folder))

        m.construct_model()
        m.construct_balances()

        for conv_cost in f["conv_cost"]:
            # Run No Storage
            case_name = ("BL_" +
                         "cy" + str(climate_year) +
                         "_d" + str(distance) +
                         "_ss" + str(self_sufficiency) +
                         "_os" + str(offshore_share) +
                         "_conv_cost" + str(conv_cost)
                         )
            print(case_name)

            m = adapt_conversion_costs(m, conv_cost)
            m = fix_technology_sizes_zero(m, all_tecs)

            if test_p:
                m.data.model_config["reporting"]["case_name"][
                    "value"] = "TEST " + case_name
            else:
                m.data.model_config["reporting"]["case_name"][
                    "value"] = case_name

            m.solve()
            with f_lock:
                m.write_results()

            model = m.model[m.info_solving_algorithms[
                "aggregation_model"]].periods["period1"]
            bl_emissions = model.var_emissions_net.value

            # Run with storage
            conv_cap = 1
            m = unfix_technology_sizes(m, all_tecs)
            emission_red_feasible = True
            em_index = 0
            while emission_red_feasible and em_index <= len(f["emission_red"]) - 1:

                # PRIO 0
                emission_red = f["emission_red"][em_index]

                case_name = ("Storage_Prio0_" +
                             "cy" + str(climate_year) +
                             "_d" + str(distance) +
                             "_ss" + str(self_sufficiency) +
                             "_os" + str(offshore_share) +
                             "_conv_cost" + str(conv_cost) +
                             "_emission_red" + str(emission_red) +
                             "_conv_cap" + str(1)
                             )

                emission_limit = emission_red * bl_emissions
                m = adapt_emission_lim(m, emission_limit)

                if test_p:
                    m.data.model_config["reporting"]["case_name"][
                        "value"] = "TEST " + case_name
                else:
                    m.data.model_config["reporting"]["case_name"][
                        "value"] = case_name

                m.solve()
                with f_lock:
                    m.write_results()

                if m.solution.solver.termination_condition in [
                    pyo.TerminationCondition.infeasibleOrUnbounded,
                    pyo.TerminationCondition.infeasible,
                    pyo.TerminationCondition.unbounded,
                ]:
                    emission_red_feasible = False

                if emission_red_feasible:
                    tecs_installed = get_technology_sizes(m, all_tecs)

                    # PRIO 1
                    sub_prio1 = 1
                    for tec_installed0 in tecs_installed:
                        prio_name = "Storage_Prio1-" + str(sub_prio1)
                        tecs_installed1 = run_prio(m, [tec_installed0])
                        sub_prio1 = sub_prio1 + 1

                        sub_prio2 = 1
                        for tec_installed1 in tecs_installed1:
                            prio_name = "Storage_Prio2-" + str(sub_prio2)
                            tecs_to_zero2 = [tec_installed0, tec_installed1]
                            tecs_installed2 = run_prio(m, tecs_to_zero2)
                            sub_prio2 = sub_prio2 + 1

                            sub_prio3 = 1
                            for tec_installed2 in tecs_installed2:
                                prio_name = "Storage_Prio3-" + str(sub_prio3)
                                tecs_to_zero3 = tecs_to_zero2 + [tec_installed2]
                                run_prio(m, tecs_to_zero3)
                                sub_prio3 = sub_prio3 + 1



                em_index += 1

                if emission_red_feasible:
                    conv_cap_feasible = True
                    conv_cap_index = 0
                    while conv_cap_feasible and conv_cap_index <= len(
                            f["conv_cap"]) - 1:
                        conv_cap = f["conv_cap"][conv_cap_index]

                        case_name = ("Storage_Prio0_" +
                                     "cy" + str(climate_year) +
                                     "_d" + str(distance) +
                                     "_ss" + str(self_sufficiency) +
                                     "_os" + str(offshore_share) +
                                     "_conv_cost" + str(conv_cost) +
                                     "_emission_red" + str(emission_red) +
                                     "_conv_cap" + str(round(conv_cap,2))
                                     )

                        m = adapt_conv_cap(m, conv_cap)

                        if test_p:
                            m.data.model_config["reporting"]["case_name"][
                                "value"] = "TEST " + case_name
                        else:
                            m.data.model_config["reporting"]["case_name"][
                                "value"] = case_name
                        m = unfix_technology_sizes(m, all_tecs)

                        m.solve()
                        with f_lock:
                            m.write_results()

                        if m.solution.solver.termination_condition in [
                            pyo.TerminationCondition.infeasibleOrUnbounded,
                            pyo.TerminationCondition.infeasible,
                            pyo.TerminationCondition.unbounded,
                        ]:
                            conv_cap_feasible = False


                        if conv_cap_feasible:
                            tecs_installed = get_technology_sizes(m, all_tecs)

                            # PRIO 1
                            sub_prio1 = 1
                            for tec_installed0 in tecs_installed:
                                prio_name = "Storage_Prio1-" + str(sub_prio1)
                                tecs_installed1 = run_prio(m, [tec_installed0])

                                sub_prio2 = 1
                                for tec_installed1 in tecs_installed1:
                                    prio_name = "Storage_Prio2-" + str(sub_prio2)
                                    tecs_to_zero2 = [tec_installed0, tec_installed1]
                                    tecs_installed2 = run_prio(m, tecs_to_zero2)
                                    sub_prio2 = sub_prio2 + 1

                                    sub_prio3 = 1
                                    for tec_installed2 in tecs_installed2:
                                        prio_name = "Storage_Prio3-" + str(sub_prio3)
                                        tecs_to_zero3 = tecs_to_zero2 + [tec_installed2]
                                        run_prio(m, tecs_to_zero3)
                                        sub_prio3 = sub_prio3 + 1

                                sub_prio1 = sub_prio1 + 1

                        conv_cap_index += 1
