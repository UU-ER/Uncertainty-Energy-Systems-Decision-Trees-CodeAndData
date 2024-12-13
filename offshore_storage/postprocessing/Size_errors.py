import os
from pathlib import Path
import numpy as np

import matplotlib.pyplot as plt
import pandas as pd

# Specify the folder containing the files
folder_path = Path("C:/Users/6574114/OneDrive - Universiteit Utrecht/Offshore "
                "Storage_Full Paper/Results/all_cys/20241112/")

predictions = pd.read_excel(folder_path / "Predictions.xlsx", header=[0,1],
                            index_col=0,skiprows=[2,3])

prediction_error = predictions["errors_sizes_rel"]



for tec in prediction_error:
    values = prediction_error[tec][~prediction_error[tec].isin([np.inf, -np.inf])]
    values = values.fillna(0)
    inf_count = prediction_error[tec].isin([np.inf, -np.inf]).sum()


    fig, axs = plt.subplots(1,2)

    # Histogram of values on the left
    axs[0].hist(values, bins=20, color='blue', alpha=0.7, edgecolor='black')
    axs[0].set_xlabel('Values')
    axs[0].set_ylabel('Frequency (Histogram)', color='blue')
    axs[0].tick_params(axis='y', labelcolor='blue')

    # Bar chart for NaN count on the right
    axs[1].bar(['NaN Count'], [inf_count], color='red', alpha=0.7, width=0.4)
    axs[1].set_ylabel('NaN Count (Bar)', color='red')
    axs[1].tick_params(axis='y', labelcolor='red')

    # Align y-axis
    axs[0].set_ylim(0, max(axs[0].get_ylim()[1], axs[1].get_ylim()[1]))
    axs[1].set_ylim(axs[0].get_ylim())

    # Show plot
    plt.title(tec)
    plt.tight_layout()
    plt.savefig(folder_path / ("Size_error" + tec + ".svg"))
