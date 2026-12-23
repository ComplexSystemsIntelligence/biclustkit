# 7 Multi-block data and linked tables

> Data often come in several tables. The same products are scored by several panels of assessors; the same universities are described by indicators in several fields;

Source: https://complexsystemsintelligence.github.io/biclustkit/book/07-multi-block-data-and-linked.html

## Chapter 7
Multi-block data and linked tables

Data often come in several tables. The same products are scored by several panels of assessors; the same universities are described by indicators in several fields; alarms are linked to plant units in one table and to operator actions in another. This chapter covers two situations. When several tables describe the same objects, CLUSTATIS groups the tables whose views of the objects agree. When tables share some of their entities, linked blocks select members of every entity set so that all tables are dense on them, a multi-block extension of MDMBC developed for the package. The linked tables are introduced on the shop of the toy example, whose baskets are joined by a second table of suppliers, and the chapter shows how the same data become a schema of the cocross toolbox, which orders all entity sets at once.

| Data | Several tables of the same objects; or tables that share entity sets |
|---|---|
| Question | Which tables agree? Which members of the linked entity sets go together in every table? |
| Input | A list of object×variable tables; or a LinkedTables object |
| Result | Clusters of tables with their compromises; linked blocks |
| In biclustkit | CLUSTATIS, StatisRowClustering, rv_coefficient, LinkedTables, LinkedBlocks |
|  |

### 7.1 Tables of the same objects

Let X1,…,XB be B tables with the same n rows (objects) and p1,…,pB columns (variables), for example the scores of B assessors for the same n products. Each table gives its own view of the objects, and the question is whether the views agree. The tables cannot be compared column by column, because their variables differ; they can be compared through the configurations of the objects they induce. The configuration matrix of a column-centred table is Wb=XbXbT, an n×n matrix of scalar products between the objects. Two tables that place the objects in the same relative positions have proportional configuration matrices, whatever their variables.

The RV coefficient of Escoufier measures this agreement [[73](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@escoufier:1973)]:

| RV⁡(Xa,Xb)=tr⁡(WaWb)tr⁡(Wa2)tr⁡(Wb2)∈[0,1]. | (7.1) |
|---|---|

It is a correlation coefficient between configurations: one when the configurations are proportional, near zero when they are unrelated. STATIS combines the tables into a compromise, a weighted sum of the normalised configuration matrices with weights from the first eigenvector of the matrix of RV coefficients, so that tables that agree with the others weigh more [[74](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@lavit:1994)]. statis_compromise computes it; StatisRowClustering clusters the objects on the principal coordinates of the compromise.

### 7.2 CLUSTATIS: clusters of tables

When the tables do not all agree, a single compromise is a poor summary. Llobell, Cariou, Vigneau, Labenne and Qannari proposed CLUSTATIS, which groups the tables and gives every group its own compromise [[75](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@llobell:2020)]. The loss of a group G with compromise CG (normalised to unit norm) is

| L(G)=∑b∈G∥Wb−αbCG∥2,αb=tr⁡(WbCG), | (7.2) |
|---|---|

the part of each configuration that the compromise does not explain. The method is agglomerative: starting from single tables, it merges the two groups whose merger increases the total loss the least, records the increase, and continues until one group remains. The number of groups is read from the history: the increase jumps when groups that do not belong together are forced into one. A consolidation step then reassigns every table to the compromise with which it has the largest RV coefficient, as k-means does after a hierarchical clustering. Tables whose RV with their compromise stays below noise_threshold go to a noise cluster, labelled −1: an assessor who scores at random should not distort the compromise of any group.



Example 7.1: Assessors who agree

Task. Thirty objects are described by 18 simulated tables, as if 18 assessors had scored them with their own variables. Five tables of 3–6 variables derive from each of three latent two-dimensional configurations by a random linear map and noise, and three more tables are pure noise. Which tables agree?

```
n = 30
views = [
    rng.normal(size=(n, 2)) for _ in range(3)
]  # three latent configurations
tables, groups = , 
for g, V in enumerate(views):
    for _ in range(5):
        A = rng.normal(size=(2, rng.integers(3, 7)))
        tables.append(V @ A + rng.normal(0, 0.4, (n, A.shape[1])))
        groups.append(g)
for _ in range(3):  # three tables of pure noise
    tables.append(rng.normal(size=(n, 4)))
    groups.append(-1)

```

Example 09_multiblock/plot_01_clustatis:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/09_multiblock/plot_01_clustatis.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/09_multiblock/plot_01_clustatis.ipynb)

```
cs = bk.CLUSTATIS(noise_threshold=0.3).fit(tables)
print("clusters:", cs.n_clusters_)
print("labels:", cs.labels_)
print("planted:", np.array(groups))
print("RV with the compromise:", cs.rv_.round(2))

```

Example 09_multiblock/plot_01_clustatis:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/09_multiblock/plot_01_clustatis.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/09_multiblock/plot_01_clustatis.ipynb)

Results. CLUSTATIS finds the three groups and the three noise tables exactly. The RV coefficients of the tables with their compromises are 0.77–0.97, those of the noise tables 0.16–0.19. Figure [7.1] shows the matrix of RV coefficients, whose block structure is the result, and the agglomeration history, whose jump at three clusters is the choice of their number.

![Figure 7.1](https://complexsystemsintelligence.github.io/biclustkit/book/figures/09_multiblock/plot_01_clustatis_1.png)

Figure 7.1. Left: RV coefficients between the 18 tables, three groups of five and three noise tables. Right: the increase of the CLUSTATIS loss in the agglomeration; the jump marks three clusters.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/09_multiblock/plot_01_clustatis.ipynb)[Example `plot_01_clustatis.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/09_multiblock/plot_01_clustatis.html)

Lesson. Tables with different variables can be compared through the configurations of the objects they induce; a noise cluster keeps tables that agree with nobody from distorting the compromises.

### 7.3 Linked tables

The second situation is different. The tables do not describe the same objects; they share some of their entity sets. In the event data of a plant, the alarms are linked to the plant units they belong to by one binary table and to the operator actions that follow them by another; the two tables share the alarms. In a scientometric data set, authors are linked to papers and papers to keywords; the two tables share the papers. A LinkedTables object holds such data: named entity sets with their labels, and binary relations between pairs of them.

The structure of such data is a graph of entity sets, a schema: every entity set is a node, every table an edge between two nodes (fig. [7.2], top). A chain customer–product–supplier, a star with alarms in the centre and units and actions around it, or any other graph are possible. The tables of a chain can be drawn so that the shared entity set is aligned: the customer × product table above, the supplier × product table below it, with the products in the same columns (fig. [7.2], bottom).

![Figure 7.2](https://complexsystemsintelligence.github.io/biclustkit/book/main_web37x.svg)

Figure 7.2. Linked tables of the shop. Top: the schema, a chain of three entity sets joined by two tables. Bottom: the two tables aligned on the shared products, with two linked blocks, breakfast (blue) and coffee (vermilion); each block is dense in both tables at once.

A linked block selects a set of members Me from every entity set e such that every relation between two selected sets is dense on the selected members: the share of ones of the relation (e,f) on Me×Mf is at least a minimum purity. A linked block of the plant data is a group of alarms together with the units they belong to and the actions that respond to them. No bicluster of one table alone can express it, and the concatenation of the tables side by side, a common workaround, mixes the units and the actions into one set of columns and loses the requirement that the alarms be dense in both.

LinkedBlocks carries the search of MDMBC (section [6.3](https://complexsystemsintelligence.github.io/biclustkit/book/06-multi-way-blocks.html#x9-770006.3)) to linked tables. A random one of a random relation is the core. The member vector of every entity set is re-estimated in turn: a member of e enters the block when, in every relation that involves e and another selected entity set, its slice over the selected members of the other set has at least the minimum purity. The re-estimation repeats until no vector changes; entity sets with fewer than min_members selected members are dropped from the block; similar blocks are merged. The purity of a linked block is the smallest purity over its relations, so that a block cannot be dense in one table and sparse in the other.

The LinkedTables of the package and the Schema of the cocross toolbox describe the same thing, entity sets and the relations between them, and bk.ordering.to_schema and from_schema convert one into the other; LinkedBlocks.fit also accepts a schema directly. The cocross book treats schemas, labelled graphs and RDF knowledge graphs as linked tables (chapter 2) and orders all entity sets of a schema at once with the star algorithm and its generalisation to any schema (chapter 6) [[35](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@abonyi:cocross:2026)].



Example 7.2: Customers, products and suppliers

Task. The shop of example [1.1](https://complexsystemsintelligence.github.io/biclustkit/book/01-local-structure-biclustering-and-co.html#x4-5001r1) keeps a second table: which supplier delivers which product. The farm and the market deliver bread and butter, the farm also milk; the roaster and the wholesaler deliver coffee and sugar, the wholesaler also nappies. Which groups of customers, products and suppliers go together?

```
baskets, _ = bk.datasets.make_toy()
customers = [
    "Anna",
    "Bence",
    "Csilla",
    "Dani",
    "Eszter",
    "Feri",
    "Gabi",
    "Hanna",
]
products = ["bread", "butter", "milk", "coffee", "sugar", "nappies"]
suppliers = ["farm", "market", "roaster", "wholesaler"]
delivers = np.array(
    [
        [1, 1, 0, 0],  # bread: farm, market
        [1, 1, 0, 0],  # butter: farm, market
        [1, 0, 0, 0],  # milk: farm
        [0, 0, 1, 1],  # coffee: roaster, wholesaler
        [0, 0, 1, 1],  # sugar: roaster, wholesaler
        [0, 0, 0, 1],
    ]
)  # nappies: wholesaler
lt = bk.LinkedTables()
lt.add_relation("customer", "product", baskets, customers, products)
lt.add_relation("product", "supplier", delivers, products, suppliers)
print(lt)

```

Example 09_multiblock/plot_00_shop_links:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/09_multiblock/plot_00_shop_links.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/09_multiblock/plot_00_shop_links.ipynb)

Computation. LinkedBlocks grows blocks with a minimum purity of 0.8 in every table. Then the linked tables are converted to a cocross schema, and CoCross orders all three entity sets at once so that both tables have few crossings.

```
model = bk.LinkedBlocks(
    min_purity=0.8, min_members=2, merge_threshold=0.9, random_state=0
).fit(lt)
for b in model.blocks_[:3]:
    print(
        {
            e: [lt.entities[e][i] for i in np.flatnonzero(m)]
            for e, m in b.masks.items()
        },
        " purity",
        round(b.info["purity"], 2),
    )

```

Example 09_multiblock/plot_00_shop_links:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/09_multiblock/plot_00_shop_links.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/09_multiblock/plot_00_shop_links.ipynb)

```
schema = bk.ordering.to_schema(lt)
fit = cocross.CoCross(random_state=0).fit(schema)
for name in ["customer", "product", "supplier"]:
    print(name, [lt.entities[name][i] for i in fit.orders_[name]])

```

Example 09_multiblock/plot_00_shop_links:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/09_multiblock/plot_00_shop_links.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/09_multiblock/plot_00_shop_links.ipynb)

![Figure 7.3](https://complexsystemsintelligence.github.io/biclustkit/book/figures/09_multiblock/plot_00_shop_links_1.png)

Figure 7.3. The customer×product and product×supplier tables in the joint order of cocross. The products have one order in both tables, so the breakfast and the coffee blocks line up across them.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/09_multiblock/plot_00_shop_links.ipynb)[Example `plot_00_shop_links.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/09_multiblock/plot_00_shop_links.html)

Results. Two linked blocks span all three entity sets: Csilla, Dani, Eszter and Feri with coffee and sugar from the roaster and the wholesaler, and Anna, Bence, Csilla and Dani with bread and butter from the farm and the market; both have purity 1.0 in both tables. Milk is missing from the breakfast block although all four customers buy it: only the farm delivers milk, so in the supplier table the milk slice has density 0.5. A third block — the coffee drinkers with milk, coffee and sugar — lives in the customer table only; no pair of suppliers delivers all three. The cocross order puts Anna, Bence, Csilla and Dani first, then Hanna, Eszter and Feri; butter, bread and milk before sugar and coffee; and the market and the farm before the roaster and the wholesaler, so that the two blocks line up across the tables (fig. [7.3]).

Lesson. A linked block must be dense in every table it touches, so the second table can remove members that the first alone would admit. The same linked data can be passed to cocross as a schema, whose joint order is the natural picture of linked blocks.



Example 7.3: Alarms, units and actions

Task. A simulated data set links 60 alarms to 30 units and to 25 actions, with two planted linked blocks of 12 alarms, 6 units and 5 actions in a sparse background. Does LinkedBlocks find them?

```
lt, truth = bk.datasets.make_linked_tables(random_state=0)
print(lt)
model = bk.LinkedBlocks(min_purity=0.8, random_state=0).fit(lt)
for b in model.blocks_[:3]:
    print(b, "purity", round(b.info["purity"], 2))
print("planted:", truth)

```

Example 09_multiblock/plot_02_linked_tables:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/09_multiblock/plot_02_linked_tables.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/09_multiblock/plot_02_linked_tables.ipynb)

Results. The generator links 60 alarms to 30 units and to 25 actions and plants two linked blocks of 12 alarms, 6 units and 5 actions in a sparse background. The two largest linked blocks match them with Jaccard similarities of 1.00 and 0.96:

```
def jaccard(a, b):
    inter = sum(
        (a.masks[k] & b.masks[k]).sum() for k in a.masks if k in b.masks
    )
    union = sum(
        (a.masks[k] | b.masks[k]).sum()
        for k in set(a.masks) | set(b.masks)
        if k in a.masks and k in b.masks
    )
    return inter / union


print(
    np.array(
        [[jaccard(f, t) for t in truth] for f in model.blocks_]
    ).round(2)
)

```

Example 09_multiblock/plot_02_linked_tables:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/09_multiblock/plot_02_linked_tables.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/09_multiblock/plot_02_linked_tables.ipynb)

The third block, 13 alarms with 2 units and no actions, has a purity of 1.0 but spans one table only. It is a dense pattern of the alarm–unit table that has no counterpart among the actions; whether it is interesting depends on the question, and the entity sets in a block’s masks tell which tables support it. Figure [7.4] shows the two linked blocks in both tables.

![Figure 7.4](https://complexsystemsintelligence.github.io/biclustkit/book/figures/09_multiblock/plot_02_linked_tables_1.png)

Figure 7.4. The two largest linked blocks in the alarm×unit and the alarm×action tables, rows and columns reordered by the blocks. The same alarms are dense in both tables.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/09_multiblock/plot_02_linked_tables.ipynb)[Example `plot_02_linked_tables.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/09_multiblock/plot_02_linked_tables.html)

Lesson. On larger data the linked search finds planted linked blocks almost exactly; blocks that span one table only are reported too, and the entity sets in their masks tell them apart.

Multi-block or linked

Use CLUSTATIS when the tables describe the same objects with different variables and the question is which tables agree. Use linked blocks when the tables share entity sets and the question is which members of all sets go together. If the tables describe the same objects with the same variables, stack them into an array and use the multi-way methods of chapter [6](https://complexsystemsintelligence.github.io/biclustkit/book/06-multi-way-blocks.html#x9-710006) and section [6.3](https://complexsystemsintelligence.github.io/biclustkit/book/06-multi-way-blocks.html#x9-770006.3).

In a nutshell: Multi-block and linked data

- Tables of the same objects are compared through their configuration matrices; the RV coefficient is the correlation of two configurations, and STATIS combines tables into a compromise.
- CLUSTATIS groups the tables agglomeratively by the loss of the group compromises, chooses the number of groups at the jump of the loss, consolidates, and sends disagreeing tables to a noise cluster.
- A linked block selects members of several entity sets so that every relation between them is dense; LinkedBlocks grows such blocks with the slice test of MDMBC.

With the chapters on arrays and linked tables, the methods of the book are complete. The fourth part asks how good their results are: how to measure the agreement of found blocks with known ones, how to tell real blocks from artefacts of the search, how to choose a method, and how to draw blocks so that a reader sees them.

### Exercises



1.
Show that the RV coefficient of a table with itself after a rotation of its variables is one.

2.
Lower the noise of the CLUSTATIS example until the noise tables are no longer recognised. At what RV with the compromise should the noise threshold be set?

3.
Concatenate the alarm–unit and alarm–action tables side by side and run MDMBC on the result. Compare its blocks with the linked blocks.

4.
In example [7.2], let the market also deliver milk. Which linked blocks change, and why?

5.
Add a third relation, units × actions, to the linked tables of the example. How does the search change, and when does a block need all three relations to be dense?
