"""
Blocks across linked tables
===========================

Alarms are linked to plant units and to operator actions.  A linked block
selects alarms, units and actions so that both tables are dense on the
selected members.
"""
import biclustkit as bk

lt, truth = bk.datasets.make_linked_tables(random_state=0)
print(lt)
model = bk.LinkedBlocks(min_purity=0.8, random_state=0).fit(lt)
for b in model.blocks_[:3]:
    print(b, "purity", round(b.info["purity"], 2))
print("planted:", truth)
