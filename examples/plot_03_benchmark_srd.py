"""
Benchmarking methods and ranking them with SRD
==============================================

Planted blocks give a ground truth; every method is scored by several
external measures, and the sum of ranking differences ranks the methods
over all data sets and measures at once (uses *srdkit* when installed).
"""
import biclustkit as bk

datasets = bk.benchmark.benchmark_suite(kinds=("constant", "additive"), noise_levels=(0.1, 0.3),
                                        overlap=(False,), random_state=0)
methods = {
    "ISA": bk.ISA(random_state=0),
    "Plaid": bk.Plaid(3, random_state=0),
    "LAS": bk.LAS(3, random_state=0),
    "FABIA": bk.FABIA(3, random_state=0),
    "SSVD": bk.SSVD(3, random_state=0),
}
results = bk.benchmark.run_benchmark(methods, datasets)
print(results[results.measure == "recovery"].pivot(index="dataset", columns="method", values="value").round(2))
print(bk.benchmark.srd_ranking(results))
