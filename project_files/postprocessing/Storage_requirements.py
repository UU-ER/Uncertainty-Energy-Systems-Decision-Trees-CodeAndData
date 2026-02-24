import os
from pathlib import Path
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import pandas as pd

# Specify the folder containing the files
folder_path = Path(r"\\ad.geo.uu.nl\Users\StaffUsers\6574114\EhubResults"
                   r"\StorageOffshore\20241112_Results_h2_market_storage_requirements")
results_dir = Path("C:/Users/6574114/OneDrive - Universiteit Utrecht/Offshore "
                   "Storage_Full Paper/Results/all_cys/20241112")
storage_requirements = pd.read_excel(folder_path / "Summary_Calculations.xlsx",skiprows=[0,1,2])

def get_bins(bin_width, v):
    f = 1 / bin_width

    min_bin = round((v.min() - bin_width)*f)/f
    max_bin = round((v.max() + bin_width)*f)/f

    bins = np.arange(min_bin, max_bin, bin_width)
    return bins

plt.hist(storage_requirements["storage requriements"], bins=get_bins(0.02,
                                                                     storage_requirements["storage requriements"]), color='black')
plt.xlim([0,0.6])
plt.show()
plt.savefig(results_dir / "StorageRequirements.svg")

