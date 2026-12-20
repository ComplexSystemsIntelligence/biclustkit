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
2. Binary blocks: the closure operators, four names of one rectangle (biclusters, closed itemsets, formal concepts, Boolean factors, bicliques), the concept lattice, Close-by-One traced step by step, Bimax, BitTable, BiBit, noise and its remedies, Boolean factors, from numbers to bits (absolute, quantile, z-score and Otsu thresholds, three states, ordinal levels, the threshold stack), the Southern Women

Part II, Biclustering a matrix

3. Co-clustering: spectral, modularity and information-theoretic partitions, ordering and cutting with cocross (crossings, barycentric ordering, grouping efficacy, structure test), the latent block model, ICL, sparse biclustering
4. Biclusters in numeric data: Cheng and Church, ISA, LAS, Plaid, xMotifs, QUBIC, UniBic, each traced step by step
5. Factors, layers and fuzzy blocks: FABIA, the sparse SVD, tiling and minimum description length, FCCM and Fuzzy CoDoK

Part III, Beyond the matrix

6. Multi-way blocks: closed n-sets, Boolean tensor factorization, MDMBC with a traced hill climb, fuzzy MDMBC, tensor block models and triclustering
7. Multi-block data and linked tables: CLUSTATIS, linked blocks, cocross schemas

Part IV, Evaluation

8. Measuring blocks and choosing methods: Jaccard, recovery, relevance, consensus, RNIA and cell measures under controlled distortions; internal measures; significance and stability; benchmarks and the sum of ranking differences
9. Seeing blocks

Part V, Case studies

10. Genes and cancer: the yeast cell cycle; 35 cancer data sets
11. Plants and universities: alarms and operator actions in an alkylation plant; the Leiden Ranking in four dimensions

Appendices: API reference and catalogue of the example scripts.

Building the book
-----------------

``book/build.sh`` runs every example script, saves its figures, generates the
appendices and typesets the PDF (TeX Live with the raleway, plex, libertinus
and biblatex packages). ``python book/epub/make_epub.py`` and
``python book/web/make_web.py`` produce the EPUB and the web edition.
