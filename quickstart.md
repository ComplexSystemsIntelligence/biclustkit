> Every estimator follows the scikit-learn pattern fit(X) and stores its result as blocks_, a biclustkit.BlockSet. A block keeps one boolean mask per dimension (and graded memberships for fuzzy estimators).

Source: https://complexsystemsintelligence.github.io/biclustkit/quickstart.html

# Quick start

```python
import biclustkit as bk

X, truth = bk.datasets.make_planted_blocks((80, 40, 10), n_blocks=3, kind="binary",
                                           noise=0.05, background=0.05, random_state=5)
model = bk.MDMBC(search="population", random_state=0).fit(X)
bk.metrics.external_report(model.blocks_, truth)

```

Every estimator follows the scikit-learn pattern `fit(X)` and stores its result as `blocks_`, a [`biclustkit.BlockSet`](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet). A block keeps one boolean mask per dimension (and graded memberships for fuzzy estimators).

The workflow of the book:

1. **Data** - load or generate (`biclustkit.datasets`, `biclustkit.io`).

2. **Binarization** - an explicit, recorded step (`biclustkit.binarize`).

3. **Block discovery** - an estimator from `biclustkit.models`, then `biclustkit.select` to keep a readable set of blocks.

4. **Checking** - `biclustkit.significance`, `biclustkit.metrics` and `biclustkit.benchmark`.

5. **Seeing** - `biclustkit.viz`.
