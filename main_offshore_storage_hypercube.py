import os
import numpy as np
import pandas as pd
from pathlib import Path
import concurrent.futures
import multiprocessing
import time

import adopt_net0 as adopt
from offshore_storage.utilities import (run_model_from_sample, sample)

if __name__ == '__main__':
    # Testing parameters
    test_loop = 1000
    create_sample = 1
    test_periods = 0

    if create_sample:
        sample(test_loop)

    # Paths
    sample_data_path = Path("offshore_storage/data/DataSample.csv")
    input_data_path = Path("offshore_storage/model_input")

    # Copy technology data
    adopt.copy_technology_data(input_data_path,
                               "offshore_storage/data/technology_files")

    # Read samples
    sample = pd.read_csv(sample_data_path, header=[0,1])
    sample[("global","cy")] = 2009


    if test_loop:
        sample = sample[0:test_loop]

    # File lock
    file_lock = multiprocessing.Manager().Lock()

    # Run model
    workers = os.cpu_count()

    with concurrent.futures.ProcessPoolExecutor(max_workers=int(workers/3)) as executor:
        futures = [executor.submit(run_model_from_sample, input_data_path, f, test_periods, file_lock) for _, f in sample.iterrows()]
    #
    # for idx, f in sample.iterrows():
    #     run_model_from_sample(input_data_path, f, test_periods, file_lock)

