import pandas as pd
from scipy.stats import qmc

ranges = pd.read_excel("C:/Users/6574114/PycharmProjects/PyHubProductive"
                       "/offshore_storage/data/DataRanges_Sampling.xlsx")
# ranges = pd.read_excel("../data/DataRanges_Sampling.xlsx")
ranges = ranges.set_index(["Var_type", "Var"])

var_names = ranges.index

lb = ranges["min"].to_list()
ub = ranges["max"].to_list()

sampler = qmc.LatinHypercube(d=len(ranges))
sample = sampler.random(n=1000)

sample_scaled = qmc.scale(sample, lb, ub)

sample_scaled = pd.DataFrame(sample_scaled)
sample_scaled.columns = var_names

sample_scaled.to_csv("../data/DataSample.csv")
