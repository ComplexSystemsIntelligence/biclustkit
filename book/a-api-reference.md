# A API reference

> The public objects of the package, module by module, with their call signatures and the first sentence of their documentation.

Source: https://complexsystemsintelligence.github.io/biclustkit/book/a-api-reference.html

## Appendix A
API reference

The public objects of the package, module by module, with their call signatures and the first sentence of their documentation. The complete reference with all parameters, attributes and examples is part of the online documentation.

### A.1 Blocks and linked tables: biclustkit.core



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| Block class | One block (bicluster, tricluster, n-set). |
|  |  |
| BlockSet class | An ordered collection of blocks living in the same array. |
|  |  |
| BaseBlockEstimator class | Common interface. |
|  |  |
| check_array_nd function | Convert input to a dense ndarray and check its dimensionality. |
|  |  |
| check_random_state function |  |
|  |  |
| labels_of function | Axis labels of a pandas object or xarray DataArray, else None. |
|  |  |
| LinkedTables class | Entity sets and the relations (matrices) between them. |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.2 Binarization: biclustkit.binarize



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| Threshold class | Binarize by a threshold. |
|  |  |
| TriState class | Three-state coding: +1 above the upper, -1 below the lower threshold, 0 between. |
|  |  |
| Discretizer class | Discretization into n_bins ordinal levels 0, ..., n_bins-1 (per column by default). |
|  |  |
| ThresholdStack class | Binarize at several thresholds and stack the results as a new last dimension. |
|  |  |
| threshold_sensitivity function | Refit estimator on the data binarized at each quantile. |
|  |  |
| otsu_threshold function | Otsu’s threshold of a 1-D sample: the cut that maximises the between-class variance. |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.3 Partitional co-clustering: biclustkit.models.partition



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| SpectralCoclustering class | Dhillon (2001) spectral co-clustering (diagonal structure), via scikit-learn. |
|  |  |
| SpectralBiclustering class | Kluger et al. |
|  |  |
| CoclustMod class | Modularity-based diagonal co-clustering (Ailem, Role and Nadif 2016). |
|  |  |
| CoclustInfo class | Information-theoretic co-clustering (Dhillon, Mallela and Modha 2003). |
|  |  |
| SeriationCoclustering class | Co-clustering by ordering and cutting (cocross). |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.4 Model-based co-clustering: biclustkit.models.model_based



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| LatentBlockModel class | Latent block model estimated by variational EM. |
|  |  |
| BipartiteSBM class | Stochastic block model of a bipartite network (the latent block model on its biadjacency matrix). |
|  |  |
| SparseBiclustering class | Sparse biclustering (Tan and Witten, 2014). |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.5 Binary blocks: biclustkit.models.binary



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| ClosedBiclusters class | All maximal all-ones biclusters (formal concepts) with minimum sizes. |
|  |  |
| Bimax class | Bimax: divide-and-conquer search for inclusion-maximal all-ones biclusters. |
|  |  |
| BiBit class | BiBit: biclusters generated from the AND-pattern of every pair of rows. |
|  |  |
| BitTable class | Frequent closed itemsets / biclusters by bit-table matrix products. |
|  |  |
| FCPMiner class | Closed patterns in -1/0/1 data with oppositely changing values. |
|  |  |
| IBBiG class | Iterative binary biclustering with an entropy-weighted score. |
|  |  |
| enumerate_concepts function | Close-by-One enumeration of the formal concepts of a binary matrix. |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.6 Numeric biclusters: biclustkit.models.numeric



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| ChengChurch class | Cheng and Church (2000): biclusters with mean squared residue below delta. |
|  |  |
| ISA class | Iterative Signature Algorithm. |
|  |  |
| Plaid class | Plaid model: the data as a sum of overlapping layers mu + alpha_i + beta_j. |
|  |  |
| XMotifs class | xMOTIFs: rows (genes) with a conserved state over a subset of columns (samples). |
|  |  |
| LAS class | Large Average Submatrices: blocks whose average is improbably large. |
|  |  |
| UniBic class | Trend-preserving biclusters from the longest common subsequence of row orderings. |
|  |  |
| QUBIC class | Qualitative biclustering. |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.7 Factor models: biclustkit.models.factor



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| BooleanMF class | Boolean matrix factorization X ~ A o B by GreConD. |
|  |  |
| FABIA class | Factor Analysis for Bicluster Acquisition. |
|  |  |
| SSVD class | Sparse SVD biclustering, layer by layer. |
|  |  |
| BooleanCP class | Boolean CP decomposition of a binary n-way tensor. |
|  |  |
| WalkNMerge class | Dense rank-one sub-tensors of a binary tensor by random walks and merging. |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.8 Fuzzy blocks: biclustkit.models.fuzzy



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| FCCM class | Fuzzy co-clustering with entropy regularisation (FCCM / 3FCCM). |
|  |  |
| FuzzyCoDoK class | Fuzzy co-clustering with quadratic regularisation (Fuzzy CoDoK, 3Fuzzy CoDoK). |
|  |  |
| FuzzyMDMBC class | Fuzzy multidimensional multiblock clustering (new method). |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.9 Multi-way blocks: biclustkit.models.multiway



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| MDMBC class | Multidimensional multiblock clustering of binary or binarized arrays. |
|  |  |
| ClosedNSets class | All closed n-sets of a binary n-way array (Data-Peeler principle). |
|  |  |
| TensorBlockModel class | Tensor block model: every mode is partitioned, the core holds block means. |
|  |  |
| DeltaTrimax class | delta-Trimax: n-clusters with mean squared residue below delta. |
|  |  |
| slice_density function | Density of ones of every category of dimension d over the other masks. |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.10 Multi-block data: biclustkit.models.multiblock



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| CLUSTATIS class | Cluster blocks of variables measured on the same objects. |
|  |  |
| StatisRowClustering class | Cluster the objects on the STATIS compromise of all blocks (Ward linkage). |
|  |  |
| LinkedBlocks class | Blocks spanning several linked tables (multi-block biclustering). |
|  |  |
| rv_coefficient function | RV coefficient of two tables of the same objects (Escoufier 1973). |
|  |  |
| statis_compromise function | STATIS compromise: weights = first eigenvector of the RV matrix. |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.11 Selecting blocks: biclustkit.select



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| remove_contained function |  |
|  |  |
| merge_similar function | Greedily merge blocks whose cell Jaccard similarity is >= threshold. |
|  |  |
| aggregate_patterns function | Merge similar patterns, then remove contained ones; score = size x purity. |
|  |  |
| greedy_tiling function | Choose blocks one by one, each time the one adding most uncovered cells. |
|  |  |
| mdl_tiling function | Select tiles that reduce the total description length of a binary array. |
|  |  |
| filter_blocks function |  |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.12 Measures: biclustkit.metrics



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| jaccard_matrix function | \|A\| x \|B\| cell-level Jaccard similarities. |
|  |  |
| match_score function | Average over the blocks of A of the best Jaccard match in B. |
|  |  |
| recovery function | How well the reference blocks are recovered by the found ones. |
|  |  |
| relevance function | How relevant the found blocks are (do they match some reference block?). |
|  |  |
| consensus function | Hungarian-matched average Jaccard; penalises extra or missing blocks. |
|  |  |
| clustering_error function | 1 - CE: matched intersection over the union with multiplicities. |
|  |  |
| rnia function | 1 - relative non-intersecting area. |
|  |  |
| cell_precision_recall function | Cell-level precision, recall and F1 of the union of the blocks. |
|  |  |
| fuzzy_jaccard function | Sum-min / sum-max similarity of the cell weights of two (fuzzy) blocks. |
|  |  |
| fuzzy_recovery function |  |
|  |  |
| external_report function | All external measures in one dictionary. |
|  |  |
| msr function | Mean squared residue of the additive model (0 for a perfect shift pattern). |
|  |  |
| scaling_msr function | MSR on the log scale: 0 for a perfect multiplicative (scaling) pattern. |
|  |  |
| variance function |  |
|  |  |
| purity function | Share of block cells equal to value (binary data: density of ones). |
|  |  |
| entropy function | Shannon entropy (bits) of the cell values of a discrete block. |
|  |  |
| order_score function | Average Kendall-type agreement of row orderings with the consensus order (2-D). |
|  |  |
| coverage function |  |
|  |  |
| internal_report function | DataFrame of internal measures, one row per block. |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.13 Significance and stability: biclustkit.significance



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| dimension_tests function | Dimension-wise t- and F-tests of every block. |
|  |  |
| permutation_test function | Permutation p-value of a block statistic. |
|  |  |
| bootstrap_stability function | Average best Jaccard match of every block across refits on subsamples. |
|  |  |
| adjust_pvalues function | Bonferroni or Benjamini-Hochberg adjusted p-values. |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.14 Benchmarks: biclustkit.benchmark



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| run_benchmark function | Fit every estimator on every data set. |
|  |  |
| srd function | Sum of ranking differences. |
|  |  |
| srd_ranking function | SRD ranking of the methods from a run_benchmark table. |
|  |  |
| benchmark_suite function | A list of (name, X, truth) synthetic data sets with planted blocks. |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.15 Data: biclustkit.datasets



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| make_planted_blocks function | Plant n_blocks blocks in an array of the given shape. |
|  |  |
| make_fuzzy_blocks function | Blocks with graded memberships. |
|  |  |
| make_linked_tables function | Binary linked tables with planted blocks spanning several relations. |
|  |  |
| make_toy function | The 8 x 6 binary teaching example of the book: two overlapping blocks. |
|  |  |
| load_southern_women function | Davis’ Southern Women: 18 women x 14 social events (binary). |
|  |  |
| load_les_miserables function | Co-appearance weights of the characters of Les Miserables (77 x 77). |
|  |  |
| long_to_tensor function | Pivot a long table into an n-dimensional array. |
|  |  |
| load_leiden function | Leiden Ranking as an institution x indicator x field x period tensor. |
|  |  |
| load_erasmus function | Erasmus mobility network (Scientific Data, 2020) as a sender x receiver x period tensor. |
|  |  |
| load_event_log function | Case x event occurrence matrix from an event log (alarm, click-stream). |
|  |  |
| data_home function | Folder of the download cache ($BICLUSTKIT_DATA or ~/biclustkit_data). |
|  |  |
| load_yeast_tavazoie function | Yeast cell-cycle expression data of Tavazoie et al. |
|  |  |
| load_cancer_benchmark function | One of the 35 cancer expression sets of de Souto et al. |
|  |  |
| CANCER_BENCHMARK constant |  |
|  |  |
| load_leiden_2026 function | CWTS Leiden Ranking Open Edition 2026, bundled extract (CC0). |
|  |  |
| LEIDEN_INDICATORS constant |  |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.16 Figures: biclustkit.viz



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| plot_bigraph function | A binary matrix as a bipartite graph, with the links of every block coloured. |
|  |  |
| block_order function | Orders of the categories that bring block members next to each other. |
|  |  |
| plot_blocks function | Heatmap of a matrix with the blocks overlaid in colour (overlaps blend). |
|  |  |
| plot_profiles function | Parallel-coordinate profiles of the block rows over all columns (block columns shaded). |
|  |  |
| plot_memberships function | Bar charts of the (fuzzy) memberships of a block, one panel per dimension. |
|  |  |
| plot_overlap function | Heatmap of the pairwise cell-level Jaccard similarities of the blocks. |
|  |  |
| plot_tensor_block function | Show an n-way block: the sub-matrix of two dimensions averaged over the others. |
|  |  |
| to_hypergraph function | Blocks as hyperedges over the categories of dimension dim. |
|  |  |
| plot_lattice function | Hasse diagram of the containment order of the blocks (concept lattice for closed patterns). |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |

### A.17 Input and output: biclustkit.io



|  |
|---|
| Object | Purpose |
|  |
|  |
|  |  |
| write_biclust function |  |
|  |  |
| read_biclust function |  |
|  |  |
| write_fimi function |  |
|  |  |
| read_fimi function |  |
|  |  |
| blocks_to_json function |  |
|  |  |
| blocks_from_json function |  |
|  |  |
| blocks_to_frame function | Long table: one row per (block, dimension, member). |
|  |  |
|  |
|  |
|  |
|  |
|  |
|  |
