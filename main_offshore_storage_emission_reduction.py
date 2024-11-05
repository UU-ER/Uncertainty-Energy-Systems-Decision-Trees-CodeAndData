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
    test_periods = 0
    result_path = Path(r"\\ad.geo.uu.nl\Users\StaffUsers\6574114\EhubResults"
                       r"\StorageOffshore\Results_HighTRL_cys_emission_reduction")
    path_ranges = "./offshore_storage/data/DataRanges_Sampling_Emission_Reduction.xlsx"


    sample_data_path = (r"\\ad.geo.uu.nl\Users\StaffUsers\6574114\EhubResults"
                        r"\StorageOffshore\Results_HighTRL_cys_corrected_em_full_sample\DataSample20241101142237.csv")
    emission_results_path = (r"\\ad.geo.uu.nl\Users\StaffUsers\6574114\EhubResults"
                        r"\StorageOffshore\Results_HighTRL_cys_corrected_em_full_sample\Summary_processed.xlsx")


    # Paths
    input_data_path = Path("offshore_storage/model_input_high_trl")

    # Copy technology data
    adopt.copy_technology_data(input_data_path,
                               "offshore_storage/data/technology_files")

    # Read samples
    sample = pd.read_csv(sample_data_path, header=[0,1])
    emission_results = pd.read_excel(emission_results_path, header=[0])
    emission_results = emission_results[emission_results["Priority"] == "1"]
    emission_results = pd.DataFrame(emission_results.set_index(["run"])[
                                        "emissions_net"])
    emission_results.columns = pd.MultiIndex.from_tuples([("global", "emissions_net")])

    sample = pd.merge(emission_results, sample, left_index=True, right_index=True)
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

    # Run model
    workers = os.cpu_count()

    with (concurrent.futures.ProcessPoolExecutor(max_workers=int(workers/1.8)) as
          executor):
        futures = [executor.submit(run_model_from_sample_emission_reduction, input_data_path, f, test_periods, file_lock) for _, f in sample.iterrows()]

    # for idx, f in sample.iterrows():
    #     run_model_from_sample_emission_reduction(input_data_path, f, test_periods, file_lock)

