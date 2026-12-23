> The anonymised log of an industrial HF alkylation plant (Bántay and Abonyi, 2024), loaded through alarmkit: 28,536 alarms and operator actions in 3,956 traces.

Source: https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_02_alarms.html

# Alarms and operator actions in an alkylation plant

The anonymised log of an industrial HF alkylation plant (Bántay and Abonyi, 2024), loaded through *alarmkit*: 28,536 alarms and operator actions in 3,956 traces. Which alarms and which actions occur together in the same traces? Routine actions that appear in most traces are removed first; MDMBC then searches for blocks of traces x events, and an acceptance rule keeps only blocks that contain at least one alarm and at least one action: a situation and the response to it.

![Six situation-response blocks (traces of the blocks only), Blocks stay within one plant section](https://complexsystemsintelligence.github.io/biclustkit/_images/sphx_glr_plot_02_alarms_001.png)

```
(726, 98) density 0.066 alarms 16 actions 82
34 blocks
 18 traces: A235 (CH), A240 (CH), O1150 (CH)
 17 traces: A223 (U1), O1036 (U1), O1118 (U1)
 15 traces: A235 (CH), O1086 (CH), O1149 (CH)
 13 traces: A235 (CH), O1150 (CH), O1237 (CH)
  4 traces: A309 (U1), O1087 (FD), O1090 (AC), O1111 (AC), O1118 (U1), O1125 (U1), O1140 (U1), O1162 (U1), O1163 (U1), O1268 (U1)
 12 traces: A309 (U1), A330 (U1), O1087 (FD)
 12 traces: A259 (CH), O1083 (02), O1145 (02)
 11 traces: A235 (CH), A240 (CH), O1086 (CH)
share of the main plant section: 0.72 (random event sets: 0.57, p = 0.002)

```

```Python
import alarmkit as ak
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import biclustkit as bk

# [snippet:data]
df = ak.datasets.load_alkylation().df
M = pd.crosstab(df["trace"], df["alarm"]).clip(
    upper=1
)  # trace x event occurrence
M = M[M.sum(axis=1) >= 5]  # traces with at least five events
share = M.mean()
M = M.loc[
    :, (M.sum(axis=0) >= 20) & (share < 0.2)
]  # neither rare nor routine events
M = M[M.sum(axis=1) >= 3]
kind = np.array(
    [c[0] for c in M.columns]
)  # 'A' alarm, 'O' operator action
section = df.drop_duplicates("alarm").set_index("alarm")["tag"]
print(
    M.shape,
    "density",
    round(M.values.mean(), 3),
    "alarms",
    (kind == "A").sum(),
    "actions",
    (kind == "O").sum(),
)

# [/snippet:data]

# [snippet:fit]
def situation_and_response(block):
    events = kind[block.masks[1]]
    return (events == "A").any() and (events == "O").any()

model = bk.MDMBC(
    n_cores=120,
    min_purity=0.75,
    min_size=3,
    search="population",
    accept=situation_and_response,
    random_state=0,
).fit(M.values)
print(len([model.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)), "blocks")
for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [model.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)[:8]:
    r, c = [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).indices()
    print(
        f"{len(r):3d} traces:",
        ", ".join(f"{e} ({section[e]})" for e in M.columns[c]),
    )
# [/snippet:fit]

# [snippet:sections]
def main_section_share(events):
    """Share of the events in their most frequent plant section."""
    s = section[events]
    return s.value_counts().iloc[0] / len(s)

observed = np.mean(
    [main_section_share(M.columns[[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks[1]]) for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [model.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)]
)
rng = np.random.default_rng(0)
null = np.array(
    [
        np.mean(
            [
                main_section_share(
                    rng.choice(M.columns, [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).shape[1], replace=False)
                )
                for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [model.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)
            ]
        )
        for _ in range(500)
    ]
)
p = (1 + np.sum(null >= observed)) / (len(null) + 1)
print(
    f"share of the main plant section: {observed:.2f}"
    f" (random event sets: {null.mean():.2f}, p = {p:.3f})"
)
# [/snippet:sections]

[top](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = [bk.BlockSet](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)(list([model.blocks_](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)[:6]), M.shape)
cols = np.flatnonzero(np.any([[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks[1] for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [top](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)], axis=0))
rows = np.flatnonzero(np.any([[b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks[0] for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [top](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)], axis=0))
[sub](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet) = [bk.BlockSet](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)(
    [[bk.Block](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block)(([b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks[0][rows], [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block).masks[1][cols])) for [b](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.Block.html#biclustkit.Block) in [top](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet)],
    (len(rows), len(cols)),
)
fig, ax = plt.subplots(
    1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.6, 1]}
)
bk.viz.plot_blocks(
    M.values[np.ix_(rows, cols)],
    [sub](https://complexsystemsintelligence.github.io/biclustkit/generated/biclustkit.BlockSet.html#biclustkit.BlockSet),
    ax=ax[0],
    labels=[[""] * len(rows), list(M.columns[cols])],
    title="Six situation-response blocks (traces of the blocks only)",
)
ax[0].set_yticks()
ax[1].hist(null, bins=25, color="0.7")
ax[1].axvline(observed, color="#D55E00", lw=2)
ax[1].set_xlabel("mean share of the main plant section")
ax[1].set_title("Blocks stay within one plant section")
plt.tight_layout()

```

**Total running time of the script:** (0 minutes 6.812 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
