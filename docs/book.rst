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

1. Local structure: biclustering and co-clustering; what a block looks like, its patterns and internal measures, structures of block sets, a map of the methods
2. One rectangle, four names: biclusters, closed itemsets, formal concepts, Boolean factors and bicliques; the concept lattice
3. From numbers to bits: thresholds, three-state coding, sensitivity to the threshold, threshold-robust blocks

Part II, Biclustering a matrix

4. Co-clustering: spectral, modularity and information-theoretic partitions, seriation and cell formation (cocross), the latent block model, ICL, sparse biclustering
5. Enumerating binary blocks: Close-by-One, Bimax, bit tables, BiBit, FCPMiner, IBBiG, the Southern Women
6. Biclusters in numeric data: Cheng and Church, ISA, LAS, Plaid, xMotifs, QUBIC, UniBic
7. Factors, layers and the selection of blocks: FABIA, the sparse SVD, tiling, minimum description length
8. Fuzzy biclustering: FCCM, Fuzzy CoDoK, fuzzy MDMBC

Part III, Beyond two dimensions

9. Multi-way blocks: closed n-sets, Boolean tensor factorization and Walk'n'Merge, tensor block models and triclustering
10. Multidimensional multiblock clustering (MDMBC)
11. Multi-block data and linked tables: CLUSTATIS, linked blocks, cocross schemas

Part IV, Evaluation

12. Measuring blocks: Jaccard, recovery, relevance, consensus, RNIA, cell measures under controlled distortions; internal measures; significance and stability
13. Choosing a method: benchmarks and the sum of ranking differences
14. Seeing blocks

Part V, Case studies

15. Gene expression: the yeast cell cycle
16. Alarms and operator actions in an alkylation plant
17. The Leiden Ranking in four dimensions
18. Choosing a method on 35 cancer data sets

Appendices: API reference and catalogue of the example scripts.

Building the book
-----------------

``book/build.sh`` runs every example script, saves its figures, generates the
appendices and typesets the PDF (TeX Live with the raleway, plex, libertinus
and biblatex packages). ``python book/epub/make_epub.py`` and
``python book/web/make_web.py`` produce the EPUB and the web edition.
