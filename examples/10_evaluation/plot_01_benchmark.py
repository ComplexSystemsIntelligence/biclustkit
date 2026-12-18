"""
Benchmarks with planted blocks
==============================

A benchmark plants blocks of known kind, size and noise, runs every method
and compares what they find with what was planted. The external measures
answer different questions: recovery asks whether every planted block was
found, relevance whether every found block is real, the clustering error
and RNIA compare the cells covered.
"""

import matplotlib.pyplot as plt

import biclustkit as bk

# [snippet:suite]
datasets = bk.benchmark.benchmark_suite(kinds=("constant", "additive"),
                                        noise_levels=(0.5, 1.0, 1.5, 2.0),
                                        overlap=(False, True), random_state=0)
print(len(datasets), "data sets:", [name for name, X, truth in datasets][:3], "...")
# [/snippet:suite]

# [snippet:run]
methods = {
    "ISA": bk.ISA(random_state=0),
    "Plaid": bk.Plaid(3, random_state=0),
    "LAS": bk.LAS(3, random_state=0),
    "FABIA": bk.FABIA(3, random_state=0),
    "SSVD": bk.SSVD(3, random_state=0),
    "ChengChurch": bk.ChengChurch(3, delta=0.5, random_state=0)
}
results = bk.benchmark.run_benchmark(methods, datasets)
print(results.head())
table = results[results.measure == "recovery"].pivot(index="dataset",
                                                     columns="method", values="value")
print(table.round(2))
# [/snippet:run]

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
rec = results[results.measure == "recovery"]
rec = rec.assign(
    noise=rec["dataset"].str.extract(r"noise([0-9.]+)", expand=False).astype(float),
    overlap=rec["dataset"].str.endswith("-ov"))
for k, (ov, title) in enumerate([(False, "Disjoint blocks"),
                                 (True, "Overlapping blocks")]):
    for name, g in rec[rec.overlap == ov].groupby("method"):
        m = g.groupby("noise")["value"].mean()
        ax[k].plot(m.index, m.values, marker="o", label=name)
    ax[k].set_xlabel("noise standard deviation (signal 3)")
    ax[k].set_title(f"{title}: mean recovery")
ax[0].set_ylabel("recovery")
ax[1].legend(frameon=False, fontsize=8, ncol=2)
plt.tight_layout()
