# 11 Plants and universities

> The last chapter applies the binary and multi-way methods to two kinds of data far from biology.

Source: https://complexsystemsintelligence.github.io/biclustkit/book/11-plants-and-universities.html

## Chapter 11
Plants and universities

The last chapter applies the binary and multi-way methods to two kinds of data far from biology. The first case is the alarm and operator-action log of an industrial alkylation plant: blocks of traces pair alarm situations with the responses of the operators, an acceptance rule steers MDMBC towards such blocks, and a randomisation test shows that the blocks follow the structure of the plant, which the search did not see. The second case is the Leiden Ranking of universities as a four-way array of universities, indicators, fields and periods: MDMBC finds profiles of excellence that a single ranking merges, and blocks that hold in some periods only describe change.

### 11.1 Alarms and operator actions

The alarm and event log of a chemical plant records what went wrong and what the operators did about it. This chapter turns the log of an industrial alkylation plant into a matrix of traces and events, removes the routine, and uses MDMBC with an acceptance rule to find blocks that pair a situation — a group of alarms — with the response to it — a group of operator actions. A randomisation test checks that the blocks are anchored in the plant sections.

| Data | An alarm and operator-action log: 28,536 events in 3,956 traces |
|---|---|
| Question | Which alarms and which operator actions recur together? |
| Input | A trace×event occurrence matrix |
| Result | Blocks of traces with the alarms and actions they share |
| In biclustkit | alarmkit.datasets.load_alkylation, MDMBC(accept=...) |
|  |

#### 11.1.1 The log

The alarm system of a process plant warns the operators of abnormal conditions, and the operators respond by actions on the control system: changing set points, switching equipment, acknowledging. Both are recorded in the event log of the distributed control system. The log analysed here comes from an HF alkylation plant and was published, anonymised, with the work of Bántay and Abonyi on the visualisation of frequent event sequences [[84](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@bantay:2024)]; the alarmkit toolbox of our group loads it as an AlarmLog. It holds 28,536 events from September to December 2020: alarms (event codes 100–499, named A<code>) and operator actions (codes above 1000, named O<code>), each with the plant section it belongs to (its tag) and the trace it is part of. A trace groups the events that belong to one episode of operation, so the 3,956 traces are the natural rows of a matrix.

Figure [11.1] shows the steps of the analysis, from the event log of the control system to blocks that are checked against the plant sections. The plant itself is anonymised in the published log: its units are known only by their section codes, so the analysis, and the drawing, work with the sections rather than with a flowsheet of the plant.

![Figure 11.1](https://complexsystemsintelligence.github.io/biclustkit/book/main_web43x.svg)

Figure 11.1. From an alarm log to tested blocks. The section codes of the events are not used by the search; they serve as independent evidence that the blocks describe real situations of the plant.



Example 11.1: From an event log to a binary matrix

Task. Turn the alarm and operator-action log into a binary matrix of traces and events.

```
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
)  # ’A’ alarm, ’O’ operator action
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

```

Example 12_cases/plot_02_alarms:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_02_alarms.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/12_cases/plot_02_alarms.ipynb)

Results. The trace × event matrix records whether an event occurred in a trace. Three filters make it informative. Traces with fewer than five events are dropped: they are routine and carry no pattern. Events that occur in fewer than 20 traces are dropped as too rare to form a block, and events that occur in a fifth of the traces or more are dropped as routine: an action that the operators take in most episodes would join every block and explain nothing. What remains is a binary matrix of 726 traces and 98 events, 16 alarms and 82 actions, with a density of 0.066. Without the filter on routine events, MDMBC finds blocks made of a handful of frequent actions only, present in hundreds of traces; they describe the routine of the control room, which is not the question.

Lesson. Filtering rare and routine events is part of the model: routine actions would join every block and explain nothing.

#### 11.1.2 Situations and responses

A block of the matrix is a group of traces in which the same events occur. The interesting blocks contain both alarms and actions: a situation and the response to it. Blocks of actions only describe procedures, such as start-ups, that do not involve alarms; blocks of alarms only describe alarm floods without a response. MDMBC can be told to keep only the blocks of interest, through its accept argument (section [6.3](https://complexsystemsintelligence.github.io/biclustkit/book/06-multi-way-blocks.html#x9-770006.3)). The rule below accepts a block if its events include at least one alarm and at least one action; because it acts inside the search, the effort of the search goes to such blocks.



Example 11.2: Situations and responses

Task. Find blocks of traces whose events include at least one alarm and at least one operator action.

```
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
print(len(model.blocks_), "blocks")
for b in model.blocks_[:8]:
    r, c = b.indices()
    print(
        f"{len(r):3d} traces:",
        ", ".join(f"{e} ({section[e]})" for e in M.columns[c]),
    )

```

Example 12_cases/plot_02_alarms:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_02_alarms.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/12_cases/plot_02_alarms.ipynb)

Results. MDMBC with a minimum purity of 0.75 finds 34 such blocks. The largest pairs the alarms A235 and A240 with the action O1150, all in plant section CH, in 18 traces; the second pairs the alarm A223 with the actions O1036 and O1118, all in section U1, in 17 traces. Several blocks share the alarm A235 with different actions (O1150, O1086 with O1149, O1150 with O1237): the same alarm is answered in different ways in different traces, which is worth a look by the engineers of the plant, because consistent responses to an alarm are a goal of alarm management. One block of four traces combines the alarm A309 with nine actions in three sections; it is a larger episode in which the response to one alarm involved several units. Figure [11.2] (left) shows six blocks on the traces they cover.

Lesson. An acceptance rule inside the search directs the effort to the blocks that answer the question.

#### 11.1.3 Do the blocks follow the plant?

The search knew nothing about the plant sections. If the blocks reflect real situations, their events should tend to come from one section, because an alarm is usually answered by an action on the same unit. The share of the events of a block that belong to its most frequent section measures this, and a randomisation test compares it with blocks of the same sizes made of random events:



Example 11.3: Do the blocks follow the plant?

Task. Test whether the events of a block come from one plant section more often than random event sets of the same size.

```
def main_section_share(events):
    """Share of the events in their most frequent plant section."""
    s = section[events]
    return s.value_counts().iloc[0] / len(s)


observed = np.mean(
    [main_section_share(M.columns[b.masks[1]]) for b in model.blocks_]
)
rng = np.random.default_rng(0)
null = np.array(
    [
        np.mean(
            [
                main_section_share(
                    rng.choice(M.columns, b.shape[1], replace=False)
                )
                for b in model.blocks_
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

```

Example 12_cases/plot_02_alarms:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_02_alarms.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/12_cases/plot_02_alarms.ipynb)

Results. On average 72% of the events of a block come from its main section, against 57% for random event sets of the same sizes; none of 500 random sets reached 0.72 (p=0.002, fig. [11.2], right). The blocks follow the structure of the plant, which the search did not see. This is the kind of external evidence that a real application needs in place of a ground truth: a property of the blocks that the method could not have optimised.

![Figure 11.2](https://complexsystemsintelligence.github.io/biclustkit/book/figures/12_cases/plot_02_alarms_1.png)

Figure 11.2. Left: six blocks of traces (rows) with alarms and operator actions (columns), on the traces of the blocks. Right: the mean share of the events of a block in its main plant section, against 500 random event sets of the same sizes.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/12_cases/plot_02_alarms.ipynb)[Example `plot_02_alarms.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_02_alarms.html)

Lesson. A property that the search could not have optimised is the best evidence that blocks are real.

#### 11.1.4 From blocks to alarm management

The blocks are candidates, not findings; their use is in the review of the alarm system. A block in which an alarm is always followed by the same action suggests that the action could be automated or the alarm redesigned. A block in which the same alarm is followed by different actions in different traces suggests that the response procedure is unclear. A block of alarms in several sections that recur together suggests a common cause upstream. In every case the next step is the event sequence: in which order the alarms and actions came, and how long after each other, which is the subject of sequence mining in alarmkit [[84](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@bantay:2024)]. The block tells where to look.

### 11.2 The Leiden Ranking in four dimensions

A university ranking reduces many indicators, fields and periods to one number per university. This chapter keeps the dimensions: it arranges the CWTS Leiden Ranking Open Edition 2026 as a four-way array of universities, indicators, fields and periods, binarizes every indicator within its field and period, and lets MDMBC find groups of universities that stand out together on some indicators in some fields and periods. The blocks show profiles — impact, international collaboration, open access — and the countries that share them, which no single ranking shows.

| Data | 812 universities×10 indicators×5 main fields×3 periods |
|---|---|
| Question | Which universities excel together, on which indicators, in which fields and periods? |
| Input | The array binarized at the upper quartile of every indicator, field and period |
| Result | Four-way blocks with their members and the countries of their universities |
| In biclustkit | datasets.load_leiden_2026, Threshold, MDMBC, significance.dimension_tests |
|  |

#### 11.2.1 The data

The CWTS Leiden Ranking measures the scientific performance of universities from their publications in the Web of Science [[85](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@waltman:2012)]. Its Open Edition, based on open bibliographic data, is published with all indicators under a CC0 licence [[86](https://complexsystemsintelligence.github.io/biclustkit/book/bibliography.html#cite.0@cwts:2026)]. The package bundles an extract of the 2026 edition: 3049 universities, the five main fields (biomedical and health sciences; life and earth sciences; mathematics and computer science; physical sciences and engineering; social sciences and humanities), three non-overlapping four-year periods (2009–2012, 2015–2018, 2021–2024) and ten indicators, all computed with full counting of core publications:

- impact: the mean normalised citation score (MNCS) and the shares of publications among the top 1% and the top 10% most cited of their field and year (PP_top_1, PP_top_10);
- collaboration: the shares of publications co-authored with another institution, with another country, with industry, and over a long distance (PP_collab, PP_int_collab, PP_industry_collab, PP_long_dist_collab);
- open access: the shares of open access publications in total, gold and green (PP_OA, PP_gold_OA, PP_green_OA).

Indicators computed from few publications are unstable, so the analysis keeps the 812 universities with at least 100 publications in every field and period; the loader returns the array and the labels of its four dimensions.



Example 11.4: A four-way array of excellence

Task. Load the Leiden Ranking extract and binarize every indicator within every field and period at the top quarter.

```
X, labels = bk.datasets.load_leiden_2026(min_publications=100)
universities, indicators, fields, periods = labels
print(X.shape)
B = bk.Threshold(method="quantile", q=0.75, axis=0).fit_transform(
    X
)  # top quarter of the universities
country = (
    bk.datasets.load_leiden_2026(as_frame=True)
    .drop_duplicates("University")
    .set_index("University")["Country"]
)

```

Example 12_cases/plot_03_leiden:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_03_leiden.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/12_cases/plot_03_leiden.ipynb)

Results. The indicators are on different scales and differ between fields, so they are binarized within every combination of indicator, field and period: a university gets a one where it is among the top quarter of the 812 universities. The array has a density of 0.25 by construction, and a block of it is a group of universities that are in the top quarter together on a set of indicators, in a set of fields, in a set of periods.

Lesson. Binarizing within each combination of indicator, field and period puts all indicators on an equal footing and gives a block a clear meaning: top quarter together.

#### 11.2.2 Blocks of excellence



Example 11.5: Blocks of excellence

Task. Find dense four-way blocks of universities, indicators, fields and periods with MDMBC.

```
model = bk.MDMBC(
    n_cores=60,
    min_purity=0.8,
    min_size=4,
    search="population",
    random_state=0,
).fit(B)
short = {
    f: "".join(w[0] for w in f.split() if w[0].isupper())
    for f in fields
}
rows = 
for k, b in enumerate(model.blocks_):
    u, i, f, p = b.indices()
    top3 = country[[universities[j] for j in u]].value_counts().head(3)
    rows.append(
        {
            "block": k,
            "universities": len(u),
            "indicators": ", ".join(indicators[j] for j in i),
            "fields": " ".join(short[fields[j]] for j in f),
            "periods": len(p),
            "countries": ", ".join(f"{c} {n}" for c, n in top3.items()),
        }
    )
summary = pd.DataFrame(rows)
print(len(summary), "blocks")
print(summary.head(8).to_string(index=False))

```

Example 12_cases/plot_03_leiden:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_03_leiden.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/12_cases/plot_03_leiden.ipynb)

Results. MDMBC with a purity of 0.8 finds 32 blocks (the table shows the first eight, with the fields abbreviated by their initials). They fall into three families.

The first family is citation impact. The largest block contains 88 universities that are in the top quarter on all three impact indicators in all five fields and all three periods; 49 of them are in the United States, 13 in the United Kingdom and 7 in Switzerland. Related blocks restrict the fields: 89 universities with high impact in the life and earth sciences and the social sciences (45 in the United States, 22 in the United Kingdom), 58 with high impact together with long-distance collaboration in the life and physical sciences (35 in the United States, 4 in Australia).

The second family combines impact with international collaboration and open access. A block of 42 universities is in the top quarter on impact, international collaboration and open access in all fields and periods; 21 are in the United Kingdom, 9 in the Netherlands, 7 in Switzerland, and only a handful in the United States. Without the impact indicators, the profile of international collaboration and open access is shared by 83 universities, again led by the United Kingdom (31), the Netherlands (10) and Switzerland (9), with Sweden and Belgium following.

The third family is open access alone, especially green open access through repositories (63 universities, United Kingdom, Netherlands, Switzerland, the United States and Australia), with variants in some fields and periods.

The two first families separate two profiles of research excellence that a single ranking merges. The universities of the impact block, mostly North American, combine very high citation impact with a share of international co-authorship that is not in the top quarter, which is consistent with a large national science system in which strong partners are found at home. The universities of the second family, mostly Western European, combine high impact with intense international collaboration and a high share of open access, which is consistent with smaller national systems and with funders that have required open access for many years. Such explanations are hypotheses that the blocks suggest, not conclusions they prove. Figure [11.3] shows the profiles of the first two blocks over all indicators and fields, and the countries of the first four blocks.

![Figure 11.3](https://complexsystemsintelligence.github.io/biclustkit/book/figures/12_cases/plot_03_leiden_1.png)

Figure 11.3. Left and middle: the share of the universities of block 0 and block 1 in the top quarter, for every indicator and field (all periods pooled); the cells of the block are framed. Right: the countries of the universities of the first four blocks.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/12_cases/plot_03_leiden.ipynb)[Example `plot_03_leiden.py` in the gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_03_leiden.html)

Lesson. The blocks separate profiles of excellence that a single ranking merges.

#### 11.2.3 Change over time

Most blocks span all three periods: excellence is persistent. Nine of the 32 blocks hold in two periods only, and they describe change. A block of 50 universities is in the top quarter on impact, international and long-distance collaboration in mathematics and the physical sciences in 2015–2018 and 2021–2024 but not in 2009–2012; 19 of them are in the United Kingdom and 15 in Australia. Two open-access blocks hold in the two earlier periods or in the two later ones, with different members, which is how the spread of open access over the period shows in the data. A four-way analysis finds such changes without being asked: the period is a dimension of the block like any other.

#### 11.2.4 Testing the blocks



Example 11.6: Testing the blocks

Task. Test every dimension of every block against its dimensional negation.

```
table, significant = bk.significance.dimension_tests(
    model.blocks_, B, alternative="greater"
)
print(
    "blocks significant in every testable dimension:",
    len(significant),
    "of",
    len(model.blocks_),
)

```

Example 12_cases/plot_03_leiden:[gallery](https://complexsystemsintelligence.github.io/biclustkit/auto_examples/12_cases/plot_03_leiden.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/biclustkit/blob/gh-pages/notebooks/auto_examples/12_cases/plot_03_leiden.ipynb)

Results. All 32 blocks are significant in every testable dimension: the universities, indicators, fields and periods of a block are each in the top quarter more often inside the block than in its dimensional negation. A dimension in which a block contains every category, such as the periods of the largest block, has no negation and is not tested (section [6.3](https://complexsystemsintelligence.github.io/biclustkit/book/06-multi-way-blocks.html#x9-770006.3)). As section [8.4](https://complexsystemsintelligence.github.io/biclustkit/book/08-measuring-blocks-and-choosing-methods.html#x11-1000008.4) explains, the tests describe the blocks rather than confirm them, because they use the data that selected the blocks; the persistence of the blocks over periods, which were not used to define them, and their clear geographical pattern, which the search did not see, are stronger evidence.

Lesson. All dimensions contribute; the tests describe the blocks, and their stability would confirm them.

#### 11.2.5 Using the blocks

The blocks are profiles, not ranks. For a university they answer the question with whom it shares its strengths, on what and since when: a university in the impact block but not in the collaboration block has a different profile from one in both, whatever their positions in a ranking. For a research policy, the blocks show which combinations of strengths occur and where, and which change. For a smaller university that does not reach 100 publications in every field, the same analysis can be repeated with a lower threshold or with fewer fields: the University of Pannonia, for instance, is in the data, but not in every main field with enough publications to enter this analysis. The bundled extract makes such analyses a few lines of code.

In a nutshell: Plants and universities

- The trace × event matrix of the alkylation log is filtered to remove short traces, rare events and routine events present in a fifth of the traces or more.
- MDMBC with an acceptance rule that requires an alarm and an action in every block finds 34 situation–response blocks.
- The events of a block come mostly from one plant section, far more than for random event sets (p=0.002), although the search did not use the sections.
- The blocks point the review of the alarm system to consistent responses, inconsistent responses and common causes.
- The Leiden Ranking Open Edition 2026 forms a four-way array of universities, indicators, fields and periods; binarizing each indicator within its field and period at the upper quartile makes the scales comparable.
- MDMBC finds 32 blocks in three families: citation impact (led by the United States), impact with international collaboration and open access (led by the United Kingdom, the Netherlands and Switzerland), and open access.
- Blocks that hold in two of three periods describe change, such as the rise of a group of universities in mathematics and the physical sciences.
- The blocks are profiles of shared strengths, a complement to rankings by a single number.

This chapter closes the book. Across the case studies the same lessons recur: decide what a block should look like before choosing a method, prepare the data so that the method can see it, prefer evidence the method could not have optimised, and report the blocks as candidates for the experts of the domain. The appendices list the functions of the package and the example scripts from which every figure of the book was made.

### Exercises



1.
Lower the routine threshold from 0.2 to 0.1. How do the blocks change, and which actions disappear from them?

2.
Replace the acceptance rule by one that requires at least two alarms. What kind of blocks does MDMBC find now?

3.
Build the linked tables trace × alarm and trace × action and run LinkedBlocks. Compare the linked blocks with the blocks of this chapter.

4.
Compute the stability of the five largest blocks with subsamples of the traces.

5.
Binarize at the upper tenth instead of the upper quarter. Which blocks survive, and which countries lead them?

6.
Run fuzzy MDMBC (section [5.5](https://complexsystemsintelligence.github.io/biclustkit/book/05-factors-layers-and-fuzzy-blocks.html#x8-670005.5)) on the shares of the five binarization levels 0.5, 0.6, 0.7, 0.8 and 0.9 at which a university is above the threshold. Which universities have intermediate memberships in the impact block?

7.
Repeat the analysis with the universities of one country and compare their blocks with the international ones.

8.
Lower min_publications to 50 and find the blocks that contain Central European universities.
