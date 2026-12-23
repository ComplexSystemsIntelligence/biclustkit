# Preface

> Clustering is usually taught as the search for groups of objects that are alike. The definition hides an assumption: that the objects are alike on every variable that describes them.

Source: https://complexsystemsintelligence.github.io/biclustkit/book/preface.html

## Preface



Clustering is usually taught as the search for groups of objects that are alike. The definition hides an assumption: that the objects are alike on every variable that describes them. Most data sets of practical interest break this assumption. Genes respond together under some conditions and not under others, universities excel together on some indicators in some fields, alarms fire together in some upsets of a plant and not in others. The structure is local. It lives in a subset of the rows and a subset of the columns of a data matrix, and in larger data sets in subsets of every dimension of an array or in groups of members that span several linked tables. This book is about finding such blocks.

The subject has many names, because it was discovered several times. Statisticians speak of direct clustering and two-mode clustering, bioinformaticians of biclustering, data miners of frequent closed itemsets and formal concepts, the text-mining community of co-clustering, and the tensor community of triclustering and multiway clustering. The literature is large and scattered over these communities, and so is the software: the best tools exist in R, in Java and in C, often as the reference implementation of a single paper, and many of them have no counterpart in Python. One observation ties the field together and runs through the whole book: on binary data a bicluster, a closed itemset, a formal concept and a factor of a Boolean matrix factorization are the same rectangle, seen from four directions.

The book grew out of the work of our research group at the University of Pannonia on closed patterns and biclustering, from the bicluster miner and the closed pattern mining algorithms of András Király, Asta Laiho and Attila Gyenesei to the multidimensional multiblock clustering (MDMBC) developed with Zsolt Tibor Kosztyán and Attila Telcs. It is accompanied by biclustkit, a Python package that implements the methods it describes: the classic biclustering algorithms, exact enumeration of closed patterns, partitional and model-based co-clustering, factor models, fuzzy co-clustering, multiway and multi-block methods, and the measures, tests and pictures that tell real blocks from noise. Every method was implemented from its published description, so that the package can be released under the MIT License; where we found a gap, we filled it with a method of our own, such as the fuzzy and population-based variants of MDMBC, the threshold stack that makes binary blocks independent of the binarization, and blocks that span linked tables.

The package belongs to a family of open toolboxes of the group, and the book uses them where they fit: fuzzyclust for fuzzy clustering, cocross for seriation, hatvis for hypergraphs, srdkit for the sum of ranking differences, and alarmkit for the industrial alarm data of one of the case studies. The examples of the book overlap deliberately with the examples of these toolboxes, so that a reader who knows one of them meets familiar data.

The book is written for data scientists who meet local structure in their data, for researchers in bioinformatics, scientometrics and process engineering, and for students who want to understand a field that is often presented as a list of algorithms. It assumes some familiarity with matrices, with basic probability and with Python, and nothing about biclustering; every concept is introduced with a small example before it is formalised, and the first examples need no background in any application field.

### How to read this book

Every chapter follows the same pattern. A short roadmap says what the chapter covers and why, and a task card states the data, the question, the input, the output and the tools. Each method is motivated first — what problem it was invented for and what it expresses — then defined, then summarised in an algorithm box and traced step by step on a small example. Every example stands in a coloured box with four parts: the task, the computation, the results with their evaluation, and the lesson. The code in an example is cut from an example script of the package, so what you read is what runs; the margin links of every listing open the script in the online gallery and as a notebook in Colab. Every figure that shows a computed result is produced by such a script. Simulated data are marked as simulated. A chapter ends with a summary box, a paragraph that leads to the next chapter, and exercises.

The book has five parts (fig. [1]). Part I lays the foundations: what local structure is, how biclustering and co-clustering differ, what a block looks like and how it is measured, and the binary block under its four names, with its exact enumeration and the binarization of numeric data. Part II covers the matrix methods: co-clustering by graph cuts, information, ordering and latent block models; the classic numeric biclustering algorithms; and factor models, the selection of blocks and fuzzy co-clustering. Part III moves to arrays with more than two dimensions, including MDMBC, and to data held in several linked tables. Part IV is about evaluation: the measures of a set of blocks, the tests of a single one, the ranking of methods, and pictures. Part V applies the methods to four real data sets: the yeast cell cycle, a benchmark of 35 cancer data sets, the alarm and operator-action log of an alkylation plant, and the Leiden Ranking in four dimensions.

![Figure 1](https://complexsystemsintelligence.github.io/biclustkit/book/main_web0x.svg)

Figure 1. The structure of the book. Rows are the five parts; an arrow means that a chapter builds on another. A reader who wants the binary methods only can read chapters 1, 2 and 6; a reader interested in partitions chapters 1, 3 and 8; the case studies (green) draw on all parts.

Three paths through the book suit different readers. For a first course, read chapters 1–4 and 8, and one case study. For the exact, binary methods and their multi-way extensions, read chapters 1, 2, 6 and 7. For co-clustering and model-based methods, read chapters 1, 3, 5 and 8. The notation is listed after this preface; it is the same throughout the book and in the code.

I thank my colleagues and former students whose work this book builds on, in particular András Király, Zsolt Tibor Kosztyán, Attila Telcs, Gyula Dörgő and László Bántay, and the members of the HUN-REN–PE Complex Systems Research Group for many discussions. The data of the alkylation plant were collected with the MOL Group. The Leiden Ranking data are published by CWTS under a CC0 licence.

Veszprém, December 2026 János Abonyi
