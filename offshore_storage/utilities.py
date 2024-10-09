import json
import time

import pandas as pd
from pyomo import environ as pyo

import adopt_net0 as adopt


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


def set_data_baseline(input_data_path, cy, distance, f_demand, f_offshore, f_self_sufficiency):
    gas_price = 26.78  # ERAA 2023
    co2_price = 113  # ERAA 2023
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
    technologies["existing"] = {"GasTurbine_simple": max(demand)}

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


#
# def adapt_model(m, cy, demand_scaling, ss, os, conv_cost, conv_cap, em_lim):
#     model = m.model[m.info_solving_algorithms["aggregation_model"]].periods["period1"]
#     set_t_full = model.set_t_full
#
#     demand, p_onshore, p_offshore = determine_time_series(demand_scaling,
#                                                           os,
#                                                           ss,
#                                                           cy)
#
#     # Adapt generic production onshore/offshore
#     time_steps = len(m.data.time_series["full"][("period1", "onshore", "CarrierData",
#                                                  "electricity", "Generic production")])
#
#     m.data.time_series["full"][("period1", "onshore", "CarrierData",
#                                 "electricity", "Generic production")] = (
#         p_onshore.to_list()[0:time_steps])
#     m.data.time_series["full"][("period1", "offshore", "CarrierData",
#                                 "electricity", "Generic production")] = (
#         p_offshore.to_list()[0:time_steps])
#     m.data.time_series["full"][("period1", "onshore", "CarrierData",
#                                 "gas", "Import price")] = conv_cost
#
#     def create_carrier_parameter(node, key, par_mutable=False):
#         # Convert to dict/list for performance
#         ts = {}
#         for car in b_node.set_carriers:
#             ts[car] = {}
#             ts[car][key] = m.data.time_series["full"]["period1"][node][
#                 "CarrierData"][car][
#                 key].to_list()
#
#         def init_carrier_parameter(para, t, car):
#             """Rule initiating a carrier parameter"""
#             return ts[car][key][t - 1]
#
#         parameter = pyo.Param(
#             set_t_full, b_node.set_carriers, rule=init_carrier_parameter,
#             mutable=par_mutable
#         )
#         return parameter
#
#     for nodename in ['onshore', 'offshore']:
#         b_node = model.node_blocks[nodename]
#         b_node.del_component('const_generic_production_index')
#         b_node.del_component('const_generic_production')
#         b_node.del_component('para_production_profile')
#         b_node.del_component('para_production_profile_index')
#         b_node.del_component('para_import_price')
#         b_node.del_component('para_import_price_index')
#
#         b_node.para_production_profile = create_carrier_parameter(nodename,
#                                                                   "Generic production")
#         b_node.para_import_price = create_carrier_parameter(nodename,
#             "Import price")
#
#         def init_generic_production(const, t, car):
#             return b_node.para_production_profile[t, car] >= \
#                 b_node.var_generic_production[t, car]
#
#         b_node.const_generic_production = pyo.Constraint(set_t_full,
#                                                          b_node.set_carriers,
#                                                          rule=init_generic_production)
#
#     m._monte_carlo_import_constraints()
#
#     # Adapt max size of network to offshore (= wind farm cap)
#     network_size = max(p_offshore.to_list()[0:time_steps])
#     b_netw = m.model[m.info_solving_algorithms[
#         "aggregation_model"]].periods["period1"].network_block[
#         "electricityOffshore"]
#     for arc in b_netw.set_arcs:
#         b_arc = b_netw.arc_block[arc]
#
#         # Size of arc
#         b_arc.var_size.setub(
#             network_size)
#
#         # CAPEX of arc
#         max_capex = (
#             b_netw.para_capex_gamma1
#             + b_netw.para_capex_gamma2 * network_size
#             + b_netw.para_capex_gamma3 * b_arc.distance
#             + b_netw.para_capex_gamma4 * network_size * b_arc.distance
#         )
#         b_arc.var_capex_aux.setub(
#             max_capex)
#         b_arc.var_capex.setub(
#             max_capex)
#
#         # Flow arc
#         b_arc.var_flow.setub(
#             network_size)
#         b_arc.var_losses.setub(
#             network_size)
#
#     # Adapt capacity power plant
#     pp_size = max(demand.to_list()[0:time_steps]) * conv_cap
#     b_tec = m.model[m.info_solving_algorithms[
#         "aggregation_model"]].periods["period1"].node_blocks["onshore"].tech_blocks_active[
#         "GasTurbine_simple_existing"]
#     b_tec.var_output.setub(
#             pp_size)
#     b_tec.var_input.setub(
#             pp_size/0.58)
#
#     def init_size_constraint(const, t):
#         return (
#             sum(
#                 b_tec.var_output[t, car_output]
#                 for car_output in b_tec.set_output_carriers
#             )
#             <= pp_size
#     )
#
#     b_tec.del_component("const_size")
#     b_tec.const_size = pyo.Constraint(
#         set_t_full, rule=init_size_constraint
#     )
#
#     if not em_lim == 999:
#         emission_limit = em_lim
#         if model.find_component("const_emission_limit"):
#             model.del_component(model.const_emission_limit)
#         model.const_emission_limit = pyo.Constraint(
#             expr=model.var_emissions_net <= emission_limit
#         )
#
#     return m
#
#
# def run_model_costs(m, factors, cy, d, ss, os, conv_cost, demand_scaling, test_periods, test_loop, file_lock):
#     start_time = time.time()
#     print(f"Start ss: {ss}, os: {os}, conv_cost: {conv_cost} at {start_time}")
#     time.sleep(2)
#
#     optimize_next = 1
#     for conv_cap in factors["conv_cap"]:
#         case_name = ("econ_" +
#                      "cy" + str(cy) +
#                      "_d" + str(d) +
#                      "_ss" + str(ss) +
#                      "_os" + str(os) +
#                      "_conv_cap" + str(round(conv_cap, 2)) +
#                      "_conv_cost" + str(conv_cost)
#                      )
#         print(case_name)
#         if optimize_next:
#             m = adapt_model(m, cy, demand_scaling,
#                             ss,
#                             os,
#                             conv_cost,
#                             conv_cap,
#                             999
#                             )
#
#             if test_periods or test_loop:
#                 m.data.model_config["reporting"]["case_name"][
#                     "value"] = "TEST " + case_name
#             else:
#                 m.data.model_config["reporting"]["case_name"][
#                     "value"] = case_name
#
#             m.solve()
#             with file_lock:
#                 m.write_results()
#
#             if m.solution.solver.termination_condition in [
#                 pyo.TerminationCondition.infeasibleOrUnbounded,
#                 pyo.TerminationCondition.infeasible,
#                 pyo.TerminationCondition.unbounded,
#             ]:
#                 optimize_next = 0
#
#     end_time = time.time()
#     print(f"End ss: {ss}, os: {os}, conv_cost: {conv_cost} at {end_time} (duration: {end_time - start_time} seconds)")
#
#
# def run_model_emissions(m, factors, cy, d, ss, os, conv_cost, demand_scaling, test_periods, test_loop, file_lock):
#     start_time = time.time()
#     print(f"Start ss: {ss}, os: {os} at {start_time}")
#     optimize_next = 1
#     for emission_red in factors["emission_red"]:
#         case_name = ("emissions_" +
#                      "cy" + str(cy) +
#                      "_d" + str(d) +
#                      "_ss" + str(ss) +
#                      "_os" + str(os) +
#                      "_emission_red" + str(emission_red) +
#                      "_conv_cost" + str(conv_cost)
#                      )
#         print(case_name)
#         if emission_red == 1:
#             em_limit = 999
#         else:
#             em_limit = emission_red * bl_emissions
#
#         if optimize_next:
#             m = adapt_model(m, cy, demand_scaling,
#                             ss,
#                             os,
#                             conv_cost,
#                             1,
#                             em_limit
#                             )
#
#             if test_periods or test_loop:
#                 m.data.model_config["reporting"]["case_name"][
#                     "value"] = "TEST " + case_name
#             else:
#                 m.data.model_config["reporting"]["case_name"][
#                     "value"] = case_name
#
#             m.solve()
#             with file_lock:
#                 m.write_results()
#             if emission_red == 1:
#                 model = m.model[m.info_solving_algorithms[
#                     "aggregation_model"]].periods["period1"]
#                 bl_emissions = model.var_emissions_net.value
#
#             if m.solution.solver.termination_condition in [
#                 pyo.TerminationCondition.infeasibleOrUnbounded,
#                 pyo.TerminationCondition.infeasible,
#                 pyo.TerminationCondition.unbounded,
#             ]:
#                 optimize_next = 0
#
#     end_time = time.time()
#     print(f"End ss: {ss}, os: {os}, conv_cost: {conv_cost} at {end_time} (duration: {end_time - start_time} seconds)")
#
#
