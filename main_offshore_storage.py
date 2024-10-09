import os
import numpy as np
import pandas as pd
from pathlib import Path
import pyomo.environ as pyo
import concurrent.futures
import multiprocessing
import tempfile
import shutil
import time

import adopt_net0 as adopt
from offshore_storage.utilities import (set_data_baseline, adapt_conversion_costs,
                                        adapt_emission_lim, adapt_conv_cap,
                                        fix_technology_sizes_zero,
                                        unfix_technology_sizes,
                                        get_technology_sizes)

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
            tecs_installed = get_technology_sizes(m, all_tecs)
        else:
            tecs_installed = {}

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


if __name__ == '__main__':
    start_time = time.time()

    # General settings
    test_loop = 1
    input_data_path = Path("offshore_storage/model_input")
    test_periods = 48
    demand_scaling = 0.2

    file_lock = multiprocessing.Manager().Lock()

    # Copy technology files
    adopt.copy_technology_data(input_data_path,
                               "offshore_storage/data/technology_files")

    # setup factors
    data_ranges = pd.read_csv("offshore_storage/data/DataRanges.csv", sep=";",
                              index_col=0)
    factors = {}
    for par in ["ss", "os", "d", "cy", "conv_cap", "conv_cost", "emission_red"]:
        if test_loop:
            factors[par] = [(data_ranges["min"][par] + data_ranges["max"][par]) / 2]
            factors["cy"] = [2000]
            factors["ss"] = [1, 2]
            factors["conv_cost"] = [100]
            factors["conv_cap"] = [0.6, 0.8]
            factors["emission_red"] = [0.8, 1]
        else:
            factors[par] = np.arange(data_ranges["min"][par],
                                     data_ranges["max"][par] + data_ranges["step"][par],
                                     data_ranges["step"][par]).tolist()
            factors["cy"] = [2000]

    factors["conv_cap"].reverse()
    factors["cy"] = [factors["cy"][0]]
    factors["emission_red"].reverse()

    with concurrent.futures.ProcessPoolExecutor() as executor:
        futures = []
        for cy in factors["cy"]:
            for d in factors["d"]:
                for ss in factors["ss"]:
                    for ofs in factors["os"]:
                        run_model(cy, d, ss, ofs,
                                  demand_scaling,
                                  factors, input_data_path,
                                  test_periods, file_lock)
                        # print(
                        #     f"Number of worker processes in the pool: {executor._max_workers}")
                        #
                        # futures.append(executor.submit(run_model, cy, d, ss, ofs,
                        #                                demand_scaling,
                        #                                factors, input_data_path,
                        #                                test_periods, file_lock))
                        print("Submitted", cy, d, ss, os)

    end_time = time.time()
    print(f"duration: {end_time - start_time} seconds")
