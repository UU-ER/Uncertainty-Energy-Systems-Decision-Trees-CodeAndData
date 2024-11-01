import os
import numpy as np
import pandas as pd
from pathlib import Path
import concurrent.futures
import multiprocessing
import datetime
import time
import json
import shutil

import adopt_net0 as adopt
from offshore_storage.utilities import (run_model_from_sample_emission_reduction, sample)

if __name__ == '__main__':
    # main parameters
    n = 1
    test_periods = 100
    all_climate_years = 1
    result_path = Path(r"\\ad.geo.uu.nl\Users\StaffUsers\6574114\EhubResults"
                       r"\StorageOffshore\Results_HighTRL_cys_emission_reduction")
    path_ranges = "./offshore_storage/data/DataRanges_Sampling_Emission_Reduction.xlsx"

    # Sample
    time_stamp = str(datetime.datetime.fromtimestamp(time.time()).strftime(
        "%Y%m%d%H%M%S"))

    sample_data_path = sample(n, time_stamp, "DataSample", path_ranges)

    # Paths
    input_data_path = Path("offshore_storage/model_input_high_trl")

    # Copy technology data
    adopt.copy_technology_data(input_data_path,
                               "offshore_storage/data/technology_files")

    # Read samples
    sample = pd.read_csv(sample_data_path, header=[0,1])
    if all_climate_years == 0:
        sample.loc[("global","cy")] = 2009
    sample.loc[:, ("global","ss")] = 1

    # File lock
    file_lock = multiprocessing.Manager().Lock()

    # Result path creation
    os.makedirs(result_path, exist_ok=True)

    # Save path to json
    with open(input_data_path / "ConfigModel.json", "r") as json_file:
        config = json.load(json_file)
    config["reporting"]["save_summary_path"]["value"] = result_path.absolute().as_posix()
    config["reporting"]["save_path"]["value"] = result_path.absolute().as_posix()
    with open(input_data_path / "ConfigModel.json", "w") as json_file:
        json.dump(config, json_file, indent=4)

    # Copy sample
    shutil.copyfile(sample_data_path, result_path / ("DataSample" + time_stamp +
                                                     ".csv"))

    # Run model
    workers = os.cpu_count()

    with (concurrent.futures.ProcessPoolExecutor(max_workers=int(workers/1.8)) as
          executor):
        futures = [executor.submit(run_model_from_sample_emission_reduction, input_data_path, f, test_periods, file_lock) for _, f in sample.iterrows()]
    #
    # for idx, f in sample.iterrows():
    #     run_model_from_sample_emission_reduction(input_data_path, f, test_periods, file_lock)

