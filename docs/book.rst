The book
========

.. image:: _static/book-cover.png
   :width: 220px
   :align: right
   :alt: Cover of Finding Blocks in Data
   :target: biclustkit-book.pdf

*Finding Blocks in Data: Biclustering, Multi-Way and Multi-Block Clustering in
Python with biclustkit* is the companion book of the package, by János Abonyi.
It develops the methods in one notation and illustrates each of them with the
scripts of the :doc:`example gallery <auto_examples/index>`, so the book, the
documentation and the code show the same results. The book is published under
the CC BY 4.0 license: read the `web edition <book/index.html>`__ or download
the `PDF <biclustkit-book.pdf>`__ or the `EPUB <biclustkit-book.epub>`__ edition.

Contents
--------

Part I, Foundations

1. Local structure: groups that hold on some variables only, blocks of matrices, arrays and linked tables, the three decisions of every method
2. What a block looks like: patterns of values, internal measures, structures of block sets, a map of the methods
3. One rectangle, four names: biclusters, closed itemsets, formal concepts and Boolean factors; the concept lattice
4. From numbers to bits: thresholds, three-state coding, sensitivity to the threshold, threshold-robust blocks

Part II, Biclustering a matrix

5. Partitioning rows and columns together: spectral, modularity and information-theoretic co-clustering
6. Model-based co-clustering: the latent block model, variational EM, ICL, sparse biclustering
7. Enumerating binary blocks: Close-by-One, Bimax, bit tables, BiBit, FCPMiner, IBBiG, the Southern Women
8. Biclusters in numeric data: Cheng and Church, ISA, LAS, Plaid, xMotifs, QUBIC, UniBic
9. Factors, layers and the selection of blocks: FABIA, the sparse SVD, tiling, minimum description length
10. Fuzzy biclustering: FCCM, Fuzzy CoDoK, fuzzy MDMBC

Part III, Beyond two dimensions

11. Closed n-sets
12. Boolean tensor factorization and Walk'n'Merge
13. Multidimensional multiblock clustering (MDMBC)
14. Triclustering and tensor block models
15. Multi-block data and linked tables: CLUSTATIS, linked blocks

Part IV, Evaluation

16. Benchmarks and external measures
17. Choosing a method: the sum of ranking differences
18. Is a block real? Significance and stability
19. Seeing blocks

Part V, Case studies

20. Gene expression: the yeast cell cycle
21. Alarms and operator actions in an alkylation plant
22. The Leiden Ranking in four dimensions
23. Choosing a method on 35 cancer data sets

Appendices: API reference and catalogue of the example scripts.

Building the book
-----------------

``book/build.sh`` runs every example script, saves its figures, generates the
appendices and typesets the PDF (TeX Live with the raleway, plex, libertinus
and biblatex packages). ``python book/epub/make_epub.py`` and
``python book/web/make_web.py`` produce the EPUB and the web edition.
