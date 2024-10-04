import numpy as np
import pandas as pd
from pathlib import Path
import pyomo.environ as pyo

import adopt_net0 as adopt
from offshore_storage.utilities import determine_time_series, set_data_baseline, adapt_model

# General settings
test_loop = 0
input_data_path = Path("offshore_storage/model_input_emissions")
test_periods = 0
demand_scaling = 0.2

# Copy technology files
adopt.copy_technology_data(input_data_path, "offshore_storage/data/technology_files")

# setup factors
data_ranges = pd.read_csv("offshore_storage/data/DataRanges_reduced.csv", sep=";", index_col=0)
factors = {}
for par in ["ss", "os", "d", "cy", "conv_cap", "conv_cost", "emission_red"]:
    if test_loop:
        factors[par] = [(data_ranges["min"][par] + data_ranges["max"][par])/2]
        factors["cy"] = [2000]
        factors["ss"] = [1.2]
        factors["conv_cost"] = [100]
        factors["conv_cap"] = [1, 0.8]
        factors["emission_red"] = [0.8, 1]
    else:
        factors[par] = np.arange(data_ranges["min"][par],
                              data_ranges["max"][par] + data_ranges["step"][par],
                              data_ranges["step"][par]).tolist()
        factors["cy"] = [2000]

factors["conv_cap"].reverse()
factors["ss"] = [factors["ss"][0]]
factors["os"] = [factors["os"][0]]
factors["d"] = [factors["d"][0]]
factors["cy"] = [factors["cy"][0]]
factors["emission_red"].reverse()

# BASELINE
# loop for reconstruction of model
for cy in factors["cy"]:
    for d in factors["d"]:
        set_data_baseline(input_data_path,
                          cy,
                          d,
                          demand_scaling,
                          0,
                          0)

        m = adopt.ModelHub()
        if test_periods:
            m.read_data(input_data_path,
                        start_period=0,
                        end_period=test_periods)
        else:
            m.read_data(input_data_path)

        m.construct_model()
        m.construct_balances()

        # loop for adaptation of model
        for ss in factors["ss"]:
            for os in factors["os"]:
                for conv_cost in factors["conv_cost"]:
                    optimize_next = 1
                    for emission_red in factors["emission_red"]:
                        case_name = ("econ_" +
                                     "cy" + str(cy) +
                                     "_d" + str(d) +
                                     "_ss" + str(ss) +
                                     "_os" + str(os) +
                                     "_emission_red" + str(emission_red) +
                                     "_conv_cost" + str(conv_cost)
                                     )
                        print(case_name)
                        if emission_red < 1:
                            em_limit = emission_red * bl_emissions
                        else:
                            em_limit = 0
                        if optimize_next:
                            m = adapt_model(m, cy, demand_scaling,
                                            ss,
                                            os,
                                            conv_cost,
                                            1,
                                            em_limit
                                            )

                            if test_periods or test_loop:
                                m.data.model_config["reporting"]["case_name"][
                                    "value"] = "TEST " + case_name
                            else:
                                m.data.model_config["reporting"]["case_name"][
                                    "value"] = case_name

                            m.solve()
                            if emission_red == 1:
                                model = m.model[m.info_solving_algorithms[
                                    "aggregation_model"]].periods["period1"]
                                bl_emissions = model.var_emissions_net.value

                            if m.solution.solver.termination_condition in [
                                pyo.TerminationCondition.infeasibleOrUnbounded,
                                pyo.TerminationCondition.infeasible,
                                pyo.TerminationCondition.unbounded,
                            ]:
                                optimize_next = 0
