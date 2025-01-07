import os
from pathlib import Path
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import pandas as pd

# Specify the folder containing the files
folder_path = Path("C:/Users/6574114/OneDrive - Universiteit Utrecht/Offshore "
                "Storage_Full Paper/Results/all_cys/20241112/")

predictions = pd.read_excel(folder_path / "Predictions.xlsx", header=[0,1],
                            index_col=0,skiprows=[2,3])

prediction_error = predictions["errors_sizes_rel"]


#
# for tec in prediction_error:
#     er = prediction_error[tec]
#
#     optimal_but_not_predicted = len(er[er==-1])
#     predicted_but_not_optimal = len(er[er==np.inf])
#     values = er[(er!=-1) & (er!=np.inf)]
#     values = values.fillna(0)
#     correctly_predicted = len(values)
#
#     values_larger10 = values[values>=5]
#     values_smaller_10 = values[values<=-5]
#     values = values[(values>=-5) & (values<=5)]
#
#     def get_bins(bin_width, v):
#         f = 1 / bin_width
#
#         min_bin = round((v.min() - bin_width)*f)/f
#         max_bin = round((v.max() + bin_width)*f)/f
#
#         bins = np.arange(min_bin, max_bin, bin_width)
#         return bins
#
#     fig, axs = plt.subplots(1,4)
#
#
#
#     axs[0].bar(['Optimal but not predicted', 'Predicted but not optimal', 'Correctly '
#                                                                           'predicted'],
#                [optimal_but_not_predicted, predicted_but_not_optimal, correctly_predicted],
#                color='red', alpha=0.7,
#                width=0.4)
#     axs[0].set_xticklabels(['Optimal but not predicted', 'Predicted but not optimal', 'Correctly '
#                                                                           'predicted'], rotation = 90)
#
#     plt.title(tec)
#
#
#     # Histogram of values on the left
#     if len(values_smaller_10) >0:
#         axs[1].hist(values_smaller_10, bins=get_bins(1, values_smaller_10), color='blue',
#                     alpha=0.7,
#                     edgecolor='black')
#
#     axs[2].hist(values, bins=get_bins(0.2, values), color='blue', alpha=0.7,
#                 edgecolor='black')
#
#     if len(values_larger10) >0:
#
#         axs[3].hist(values_larger10, bins=get_bins(1, values_larger10), color='blue',
#                     alpha=0.7,
#                     edgecolor='black')
#
#     # Align y-axis
#     axs[0].set_ylim(0, max(axs[0].get_ylim()[1], axs[1].get_ylim()[1],
#                            axs[2].get_ylim()[1], axs[3].get_ylim()[1]))
#     axs[1].set_ylim(axs[0].get_ylim())
#     axs[2].set_ylim(axs[0].get_ylim())
#     axs[3].set_ylim(axs[0].get_ylim())
#
#     # Show plot
#     plt.tight_layout()
#     plt.savefig(folder_path / ("Size_error" + tec + ".svg"))


def get_bins(bin_width, v):
    f = 1 / bin_width
    min_bin = round((v.min() - bin_width) * f) / f
    max_bin = round((v.max() + bin_width) * f) / f
    bins = np.arange(min_bin - 0.5*bin_width, max_bin + 0.5*bin_width, bin_width)
    return bins

# Initialize figure and calculate total rows
num_techs = len(prediction_error.columns)
fig, axs = plt.subplots(num_techs, 4, figsize=(16, 4 * num_techs), constrained_layout=True)

idx = 0
for tec in prediction_error:
    # Data processing

    cut_off = 2

    er = prediction_error[tec]
    a = len(er[er == -1])
    predicted_but_not_optimal = len(er[er == np.inf])
    values = er[(er != -1) & (er != np.inf)].fillna(0)
    correctly_predicted = len(values)

    # values = values[values!=0]
    values_larger10 = values[values >= cut_off]
    values_smaller_10 = values[values <= -cut_off]
    values = values[(values >= -cut_off) & (values <= cut_off)]

    # Access subplot row
    ax_row = axs[idx] if num_techs > 1 else axs

    # Bar chart
    print(values)

    ax_row[0].bar(
            ['Optimal but not predicted', 'Predicted but not optimal', 'Correctly predicted'],
            [optimal_but_not_predicted, predicted_but_not_optimal, correctly_predicted],
            color='red', alpha=0.7, width=0.4
        )
    ax_row[0].set_xticklabels(
            ['Optimal but not predicted', 'Predicted but not optimal', 'Correctly predicted'],
            rotation=90
        )
    ax_row[0].set_title(tec)

    # Histogram: Values <= -5
    if len(values_smaller_10) > 0:
        ax_row[1].hist(
            values_smaller_10, bins=get_bins(1, values_smaller_10), color='blue',
            alpha=0.7, edgecolor='black'
        )

    # Histogram: Values in [-5, 5]
    if len(values) > 0:
        ax_row[2].hist(
            values, bins=get_bins(0.5, values), color='blue', alpha=0.7,
            edgecolor='black'
        )

    # Histogram: Values >= 5
    if len(values_larger10) > 0:
        ax_row[3].hist(
            values_larger10, bins=np.arange(5 - 0.5, 70 +
                                            0.5, 1), color='blue',
            alpha=0.7, edgecolor='black'
        )

    # Align y-axes for all subplots in the row
    ax_row[0].set_ylim(0, 200)
    ax_row[1].set_ylim(0, 200)
    ax_row[2].set_xlim(-5, 5)
    ax_row[2].set_ylim(0, 200)
    ax_row[3].set_ylim(0, 5)

    idx += 1
# Save the figure
plt.savefig(folder_path / "Size_error_all.svg")

