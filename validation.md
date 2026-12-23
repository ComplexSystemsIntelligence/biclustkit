> Every estimator is checked by the test suite (pytest; 70 tests). The checks fall into four kinds. Bimax, ClosedBiclusters, BitTable and ClosedNSets return identical result sets on random matrices;

Source: https://complexsystemsintelligence.github.io/biclustkit/validation.html

# Validation

Every estimator is checked by the test suite (`pytest`; 70 tests). The checks fall into four kinds.

Exactness of the enumerators

`Bimax`, `ClosedBiclusters`, `BitTable` and `ClosedNSets` return identical result sets on random matrices; `ClosedNSets` equals a brute force enumeration of the closed 3-sets of random tensors; every `Bimax` block is verified to be all-ones and maximal; `BiBit` blocks are a subset of the formal concepts.

Recovery of planted blocks

Generators with known blocks (`make_planted_blocks`) give a ground truth. Examples of the thresholds asserted in the tests: ISA, Plaid, FABIA and spectral biclustering recover constant blocks with recovery >= 0.9; MDMBC (both searches) recovers overlapping 3- and 4-way blocks with recovery and relevance > 0.8; the latent block model reaches an adjusted Rand index > 0.9 for Bernoulli, Poisson and Gaussian data and ICL selects the true numbers of clusters; FCCM and Fuzzy CoDoK reach ARI > 0.9 on two- and three-mode co-occurrence data; IBBiG and QUBIC recover planted 20 x 10 blocks with a mean recovery >= 0.95 (10 % noise) and >= 0.85 (block mean 3, noise 1).

Designed behaviour

Cheng-Church and delta-Trimax remove exactly the noisy rows, columns and slices from an additive pattern; the dimension-wise tests accept planted blocks and reject random ones; Boolean MF covers a noise-free matrix with zero error.

Known limitations (documented, not bugs)

Mean-squared-residue methods (Cheng-Church, delta-Trimax) tend to return small low-variance regions when constant blocks are embedded in noise, as also reported by Padilha and Campello (2017). QUBIC needs the quantile `q` to be at least the share of block columns in a row. Re-implementations of R, MATLAB, Java and C++ methods have been checked on synthetic data; a side-by-side comparison with the outputs of the original programs (R biclust, fabia, runibic, blockcluster, ClustBlock; the MATLAB code of MDMBC and the bit-table method; the FCPMiner Java program) is the next validation step and needs those environments.
