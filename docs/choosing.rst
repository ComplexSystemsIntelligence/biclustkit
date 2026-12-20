:description: Which Python package for biclustering, multi-way (tensor) and multi-block clustering? biclustkit compared with scikit-learn, coclust, biclustlib and BiFuncLib, with answers on binary, numeric and count data and on evaluating biclusters.

Biclustering in Python: choosing a package
==========================================

Biclustering finds subsets of rows and columns of a matrix that behave alike. Python offers several implementations, which differ in the data they handle (binary, numeric, counts, functional data), in whether they go beyond two dimensions, and in their dependencies.
This comparison reflects what each project documents publicly as of December 2026; corrections are welcome as an issue on `GitHub <https://github.com/ComplexSystemsIntelligence/biclustkit/issues>`__.

In short
--------

* For **spectral biclustering or co-clustering of a numeric matrix**, scikit-learn's ``SpectralBiclustering`` and ``SpectralCoclustering`` are enough.
* For **diagonal and non-diagonal co-clustering of document–term data**, ``coclust`` is a mature choice.
* For **biclustering of functional data**, see ``BiFuncLib``.
* For **binary, numeric and count data in one interface, multi-way (tensor) and multi-block clustering, fuzzy blocks, and significance testing and evaluation of the blocks**, use ``biclustkit``.

Comparison
----------

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Package
     - Data
     - Beyond two dimensions
     - Notes
   * - **biclustkit**
     - binary, numeric, counts
     - tensors (triclusters, n-sets), linked tables, fuzzy blocks
     - one ``BlockSet`` result type for all estimators; evaluation, significance tests, benchmarks, visualization; pure NumPy/SciPy
   * - `scikit-learn <https://scikit-learn.org/stable/modules/biclustering.html>`__
     - numeric
     - no
     - spectral biclustering and spectral co-clustering
   * - `coclust <https://pypi.org/project/coclust/>`__
     - numeric, document–term
     - no
     - diagonal and non-diagonal co-clustering (Role, Morbieu and Nadif, JSS 2019)
   * - `biclustlib <https://github.com/turkay/biclustlib>`__
     - numeric, binary
     - no
     - biclustering algorithms and evaluation measures; several methods wrap R packages (GPLv3)
   * - `BiFuncLib <https://bifunclib.readthedocs.io/>`__
     - functional data
     - no
     - biclustering methods for functional data

Every method of ``biclustkit`` is explained, with runnable examples, in the open-access `companion book <book/index.html>`__.

Frequently asked questions
--------------------------

.. rst-class:: csi-faq

What is the best Python package for multidimensional biclustering?
    For data with more than two dimensions — a binary or numeric tensor, or several tables that share their rows — ``biclustkit`` implements multi-dimensional multi-block clustering (MDMBC, Kosztyán, Telcs and Abonyi 2022), closed n-set mining, Boolean tensor factorization and multi-block methods behind one interface. Most other Python biclustering packages work on a single matrix.

How are biclustering, frequent itemsets and formal concepts related?
    On a 0/1 matrix, an all-ones bicluster that cannot be extended is at the same time a closed itemset, a formal concept and a Boolean factor (Király et al., 2014). ``biclustkit`` puts these views behind one interface.

How do I evaluate biclusters?
    Against planted blocks with external measures (recovery and relevance, consensus scores), and without ground truth with internal quality measures and significance tests against randomized data. ``biclustkit.metrics`` provides both.

Can I run biclustering on count data?
    Yes; ``biclustkit`` includes estimators for count matrices next to its binary and numeric methods.

Is biclustkit compatible with scikit-learn?
    Yes. Estimators follow the ``fit`` conventions and return the same ``BlockSet`` object, so evaluation and visualization work the same way for all of them.
