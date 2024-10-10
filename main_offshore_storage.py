import os
import numpy as np
import pandas as pd
from pathlib import Path
import concurrent.futures
import multiprocessing
import time

import adopt_net0 as adopt
from offshore_storage.utilities import (run_model)

if __name__ == '__main__':
    start_time = time.time()

    # General settings
    test_loop = 0
    input_data_path = Path("offshore_storage/model_input")
    test_periods = 1000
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
