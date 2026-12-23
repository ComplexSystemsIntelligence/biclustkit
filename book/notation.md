# Notation

> Indices start at zero, as in Python, so that the text and the code use the same numbers. Vectors are bold lower case, matrices bold upper case, sets calligraphic.

Source: https://complexsystemsintelligence.github.io/biclustkit/book/notation.html

## Notation



Indices start at zero, as in Python, so that the text and the code use the same numbers. Vectors are bold lower case, matrices bold upper case, sets calligraphic.

| symbol | meaning |
|---|---|
| X∈ℝn×m | data matrix withnrows andmcolumns;xijits cells |
| B∈{0,1}n×m | binary (binarized) data;bijits cells |
| X∈ℝn1×⋯×nN | array withNdimensions (modes) |
| I1,I2,Id | index sets of the rows, the columns, dimensiond |
| B=(R,C) | a block (bicluster) with row setRand column setC |
| B=(M1,…,MN) | an N-way block with member setsMd⊆Id |
| 𝔹,𝔹∗ | a set of found blocks, a set of reference blocks |
| \|B\| | number of cells of a block,\|R\|⋅\|C\| |
| xiC,xRj,xRC | mean of row iover C, of column jover R, of the block |
| H(R,C) | mean squared residue of a block ([1.1](https://complexsystemsintelligence.github.io/biclustkit/book/01-local-structure-biclustering-and-co.html#x4-11002r1)) |
| R↑,C↓ | columns shared by the rows ofR; rows that have all columns ofC |
| ∨,∘ | Boolean sum (OR), Boolean product |
| zi,wj | row label and column label of a co-clustering |
| K,L | numbers of row groups and column groups |
| πk,ρl,𝜃kl | row and column proportions and block parameters of the latent block model |
| Λ,Z | loadings and factors of a factor model |
| uci,wcj | membership of objectiand typicality of itemjin clusterc |
| pdi | slice density of categoryiof dimensiondin a block |
| tr | minimum purity of MDMBC |
| J ⁡(B,B′) | Jaccard similarity of the cells of two blocks |
| SRD ⁡ | sum of ranking differences |
| RV ⁡ | RV coefficient of two configurations |
| ICL ⁡ | integrated completed likelihood |
|  |

In the code, a block is a Block, a set of blocks a BlockSet; every estimator returns its blocks in blocks_, and the two-way estimators also in the attributes rows_, columns_ and biclusters_ of the scikit-learn bicluster interface.
