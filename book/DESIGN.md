# Design of the book

*Finding Blocks in Data: Biclustering, Multi-Way and Multi-Block Clustering in
Python with biclustkit*, by János Abonyi. CC BY 4.0 (text), MIT (code).

The book follows the house style of the group's companion books (alarmkit):
LaTeX `book` class, Libertinus Serif text, Raleway headings, IBM Plex Mono code,
the Pannon blue `#285780` and the Okabe–Ito palette.

## 1. Notation

| Symbol | Meaning | Macro |
|---|---|---|
| X, B | data matrix or array; binary (binarized) data | `\mX`, `\mB` |
| I_d | index set of dimension d | `\Is` |
| (R, C) | a bicluster: row set and column set | `\Rs`, `\Cs` |
| (M_1, …, M_N) | an N-way block | `\Ms` |
| a block, a set of blocks | | `\Bk`, `\Bs` |
| R↑, C↓ | derivation operators (formal concept analysis) | `\up`, `\down` |
| J | cell Jaccard similarity | `\J` |
| H(R, C) | mean squared residue | `\MSR` |
| t_r | minimum purity of MDMBC | |

Indices start at zero, as in Python, so the text and the code use the same
numbers. The toy matrix (`bk.datasets.make_toy()`, `\toymatrix` in the
preamble) has block A = rows 0–3 × columns 0–2 and block B = rows 2–5 ×
columns 2–4.

## 2. Chapter template

Every chapter: `roadmap` box, `\taskcard{data}{question}{input}{result}{estimators}`,
theory sections with TikZ illustrations on the toy data, `algobox` with the
algorithm, `apibox` where an estimator has parameters worth explaining,
`\pysnippet` listings cut from the example scripts between
`# [snippet:name]` and `# [/snippet:name]`, figures produced by the scripts
(`\exf{section/script_n}[short]{caption}`), a `hintbox` with practical advice,
a `summarybox` and exercises.

## 3. Rules

* Every number in the text comes from the printed output of an example script.
* Every figure that shows a computed result is produced by an example script
  (`book/build_figures.py` runs all of them).
* Code listings fit in 86 characters.
* References are verified against Crossref (`references.bib`).
