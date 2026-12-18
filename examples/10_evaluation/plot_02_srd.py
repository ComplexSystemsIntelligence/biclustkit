"""
Ranking methods with the sum of ranking differences
===================================================

A benchmark gives a table of methods by measures and data sets, and the
methods rarely win everywhere. The sum of ranking differences (SRD) ranks
every method by how far its ranking of the cases is from a reference
ranking (here the row-wise maximum, the ideal method), and a randomisation
test shows which differences are larger than chance.
"""

import matplotlib.pyplot as plt

import biclustkit as bk

# [snippet:run]
datasets = bk.benchmark.benchmark_suite(kinds=("constant", "additive"),
                                        noise_levels=(0.5, 1.0, 1.5, 2.0),
                                        overlap=(False, True), random_state=0)
methods = {
    "ISA": bk.ISA(random_state=0),
    "Plaid": bk.Plaid(3, random_state=0),
    "LAS": bk.LAS(3, random_state=0),
    "FABIA": bk.FABIA(3, random_state=0),
    "SSVD": bk.SSVD(3, random_state=0)
}
results = bk.benchmark.run_benchmark(methods, datasets)
# [/snippet:run]

# [snippet:srd]
ranking = bk.benchmark.srd_ranking(results)
print(ranking)
# [/snippet:srd]

col = "SRD%" if "SRD%" in ranking.columns else ranking.columns[1]
r = ranking.sort_values(col)
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.barh(r["method"].astype(str), r[col], color="#285780")
ax.invert_yaxis()
ax.set_xlabel("SRD, % of its maximum")
ax.set_title("SRD of the methods (smaller is closer to the ideal)")
plt.tight_layout()
