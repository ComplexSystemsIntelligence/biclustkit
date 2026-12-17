"""
One rectangle, four names
=========================

On a 0/1 matrix the maximal all-ones biclusters are at the same time closed
itemsets, formal concepts and Boolean factors.  Four estimators built on the
four views return the same blocks on the book's toy example.
"""
import matplotlib.pyplot as plt

import biclustkit as bk

X, truth = bk.datasets.make_toy()
results = {
    "Bimax (biclustering)": bk.Bimax(2, 2).fit(X).blocks_,
    "ClosedBiclusters (formal concepts)": bk.ClosedBiclusters(2, 2).fit(X).blocks_,
    "BitTable (closed itemsets)": bk.BitTable(2, 2).fit(X).blocks_,
}
for name, bs in results.items():
    print(f"{name:38s}", sorted(b.shape for b in bs))
print("identical:", len({frozenset(bs) for bs in results.values()}) == 1)

bmf = bk.BooleanMF().fit(X)
print("Boolean factors:", [b.shape for b in bmf.blocks_], "errors:", bmf.reconstruction_error_)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
bk.viz.plot_blocks(X, bmf.blocks_, ax=ax[0], title="Boolean factors on the toy matrix")
bk.viz.plot_lattice(bk.ClosedBiclusters(1, 1).fit(X).blocks_, ax=ax[1])
ax[1].set_title("Concept lattice (containment of the blocks)")
plt.tight_layout()
