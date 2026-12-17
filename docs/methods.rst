Methods
=======

The table lists every estimator with the structure it finds, the method it
implements and where the original implementation lived.  Methods marked
*new* were developed for this package and the book.

.. list-table::
   :header-rows: 1

   * - Estimator
     - Finds
     - Method
     - Original software
   * - ``ClosedBiclusters``
     - maximal all-ones biclusters (formal concepts)
     - Close-by-One enumeration
     - -
   * - ``Bimax``
     - maximal all-ones biclusters
     - Prelić et al. (2006)
     - R biclust
   * - ``BiBit``
     - biclusters from row-pair patterns
     - Rodriguez-Baena et al. (2011)
     - Java
   * - ``BitTable``
     - frequent closed itemsets / biclusters
     - Király, Gyenesei, Abonyi (2014)
     - MATLAB
   * - ``FCPMiner``
     - closed patterns with opposite signs, aggregated
     - Király, Laiho, Abonyi, Gyenesei (2014)
     - Java
   * - ``IBBiG``
     - modules in noisy binary data
     - Gusenleitner et al. (2012)
     - R / Bioconductor iBBiG
   * - ``ChengChurch``
     - low mean-squared-residue biclusters
     - Cheng and Church (2000)
     - R biclust
   * - ``ISA``
     - modules by iterative signatures
     - Bergmann, Ihmels, Barkai (2003)
     - R isa2
   * - ``Plaid``
     - additive layers
     - Lazzeroni and Owen (2002); Turner et al. (2005)
     - R biclust
   * - ``XMotifs``
     - conserved discrete states
     - Murali and Kasif (2003)
     - R biclust
   * - ``LAS``
     - large average submatrices
     - Shabalin et al. (2009)
     - MATLAB
   * - ``UniBic``
     - trend-preserving biclusters
     - Wang et al. (2016)
     - R runibic
   * - ``QUBIC``
     - qualitative biclusters
     - Li et al. (2009)
     - R / Bioconductor QUBIC
   * - ``LatentBlockModel``, ``BipartiteSBM``
     - checkerboard (Bernoulli, Poisson, Gaussian), ICL model choice
     - Govaert and Nadif (2003)
     - R blockcluster, blockmodels
   * - ``SparseBiclustering``
     - checkerboard with sparse means
     - Tan and Witten (2014)
     - R sparseBC
   * - ``BooleanMF``
     - Boolean factors
     - GreConD, Bělohlávek and Vychodil (2010)
     - -
   * - ``FABIA``
     - sparse factor biclusters
     - Hochreiter et al. (2010)
     - Bioconductor fabia
   * - ``SSVD``
     - sparse SVD layers, stability selection
     - Lee et al. (2010); Sill et al. (2011)
     - R s4vd
   * - ``BooleanCP``, ``WalkNMerge``
     - Boolean tensor factors, dense sub-tensors
     - Miettinen (2011); Erdős and Miettinen (2013)
     - research code
   * - ``MDMBC``
     - overlapping n-way blocks (hill climbing; population search: *new*)
     - Kosztyán, Telcs, Abonyi (2022)
     - MATLAB
   * - ``ClosedNSets``
     - closed n-sets
     - Cerf et al. (2009), Data-Peeler principle
     - C++ d-peeler
   * - ``TensorBlockModel``
     - multi-way checkerboard with sparse core
     - Wang and Zeng (2019)
     - R tensorsparse
   * - ``DeltaTrimax``
     - low-residue n-clusters
     - Bhar et al. (2012)
     - research code
   * - ``CLUSTATIS``, ``StatisRowClustering``
     - clusters of data blocks; objects on the compromise
     - Llobell et al. (2019, 2020)
     - R ClustBlock
   * - ``LinkedBlocks``
     - blocks across linked tables
     - *new*
     - -
   * - ``FCCM``, ``FuzzyCoDoK``
     - fuzzy co-clusters (2 or more modes)
     - Oh, Honda, Ichihashi (2001); Kummamuru et al. (2003); Honda et al. (2017)
     - -
   * - ``FuzzyMDMBC``
     - n-way blocks with graded memberships
     - *new*
     - -
