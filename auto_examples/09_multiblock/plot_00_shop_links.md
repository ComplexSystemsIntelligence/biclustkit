> The shop of the book’s toy example keeps two tables: which customer bought which product, and which supplier delivers which product. The tables share the products.

Source: https://complexsystemsintelligence.github.io/biclustkit/auto_examples/09_multiblock/plot_00_shop_links.html

# Customers, products and suppliers: two linked tables

The shop of the book’s toy example keeps two tables: which customer bought which product, and which supplier delivers which product. The tables share the products. A linked block selects customers, products and suppliers so that both tables are dense on them. The same data become a cocross schema, which orders all three sets at once.

![customer x product, product x supplier](https://complexsystemsintelligence.github.io/biclustkit/_images/sphx_glr_plot_00_shop_links_001.png)

```
LinkedTables(entities: customer[8], product[6], supplier[4]; relations: customerxproduct, productxsupplier)
{'customer': ['Csilla', 'Dani', 'Eszter', 'Feri'], 'product': ['coffee', 'sugar'], 'supplier': ['roaster', 'wholesaler']}  purity 1.0
{'customer': ['Anna', 'Bence', 'Csilla', 'Dani'], 'product': ['bread', 'butter'], 'supplier': ['farm', 'market']}  purity 1.0
{'customer': ['Csilla', 'Dani', 'Eszter', 'Feri'], 'product': ['milk', 'coffee', 'sugar']}  purity 1.0
customer ['Anna', 'Bence', 'Csilla', 'Dani', 'Hanna', 'Feri', 'Eszter', 'Gabi']
product ['butter', 'bread', 'milk', 'sugar', 'coffee', 'nappies']
supplier ['market', 'farm', 'roaster', 'wholesaler']

```

```Python
import cocross
import matplotlib.pyplot as plt
import numpy as np

import biclustkit as bk

# [snippet:data]
baskets, [_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = bk.datasets.make_toy()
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
[lt](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.LinkedTables.html#biclustkit.LinkedTables) = [bk.LinkedTables](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.LinkedTables.html#biclustkit.LinkedTables)()
[lt](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.LinkedTables.html#biclustkit.LinkedTables).add_relation("customer", "product", baskets, customers, products)
[lt](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.LinkedTables.html#biclustkit.LinkedTables).add_relation("product", "supplier", delivers, products, suppliers)
print([lt](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.LinkedTables.html#biclustkit.LinkedTables))
# [/snippet:data]

# [snippet:fit]
model = bk.LinkedBlocks(
    min_purity=0.8, min_members=2, merge_threshold=0.9, random_state=0
).fit([lt](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.LinkedTables.html#biclustkit.LinkedTables))
for b in model.blocks_[:3]:
    print(
        {
            e: [[lt](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.LinkedTables.html#biclustkit.LinkedTables).entities[e][i] for i in np.flatnonzero(m)]
            for e, m in b.masks.items()
        },
        " purity",
        round(b.info["purity"], 2),
    )
# [/snippet:fit]

# [snippet:schema]
schema = bk.ordering.to_schema([lt](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.LinkedTables.html#biclustkit.LinkedTables))
fit = cocross.CoCross(random_state=0).fit(schema)
for name in ["customer", "product", "supplier"]:
    print(name, [[lt](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.LinkedTables.html#biclustkit.LinkedTables).entities[name][i] for i in fit.orders_[name]])
# [/snippet:schema]

fig, ax = plt.subplots(
    1, 2, figsize=(8, 3.4), gridspec_kw={"width_ratios": [6, 4]}
)
ro = np.asarray(fit.orders_["customer"])
po = np.asarray(fit.orders_["product"])
so = np.asarray(fit.orders_["supplier"])
ax[0].imshow(baskets[np.ix_(ro, po)], cmap="Blues", vmin=0, vmax=1.3)
ax[0].set_yticks(range(8), [customers[i] for i in ro])
ax[0].set_xticks(
    range(6), [products[i] for i in po], rotation=40, ha="right"
)
ax[0].set_title("customer x product")
ax[1].imshow(delivers[np.ix_(po, so)], cmap="Oranges", vmin=0, vmax=1.3)
ax[1].set_yticks(range(6), [products[i] for i in po])
ax[1].set_xticks(
    range(4), [suppliers[i] for i in so], rotation=40, ha="right"
)
ax[1].set_title("product x supplier")
fig.tight_layout()

```

**Total running time of the script:** (0 minutes 0.177 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
