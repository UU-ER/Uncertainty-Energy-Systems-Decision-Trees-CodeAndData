import os
import numpy as np
import pandas as pd
from pathlib import Path
import concurrent.futures
import multiprocessing
import time

import adopt_net0 as adopt
from offshore_storage.utilities import (run_model_from_sample)

if __name__ == '__main__':
    # Testing parameters
    test_loop = 0
    test_periods = 200

    # Paths
    sample_data_path = Path("offshore_storage/data/DataSample.csv")
    input_data_path = Path("offshore_storage/model_input")

    # Copy technology data
    adopt.copy_technology_data(input_data_path,
                               "offshore_storage/data/technology_files")

    # Read sample
    sample = pd.read_csv(sample_data_path, header=[0,1])

    if test_loop:
        sample = sample[0:test_loop]

    # File lock
    file_lock = multiprocessing.Manager().Lock()

    # Run model
    with concurrent.futures.ProcessPoolExecutor(max_workers=40) as executor:
        futures = [executor.submit(run_model_from_sample, input_data_path, f, test_periods, file_lock) for _, f in sample.iterrows()]
    #
    # # Run model in parallel
    # for idx, f in sample.iterrows():
    #     run_model_from_sample(input_data_path, f, test_periods, file_lock)

