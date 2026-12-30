# Decisions

Why the project is built the way it is. Add a row when a decision would surprise a new contributor.

| Decision | Reason |
|---|---|
| Flows are classified, not hosts. A host is a node, a flow is an edge | The hosts of an attack follow from its flows, and datasets label flows |
| A host is an address, never an address with a port | Address and port together make almost every node unique, with no neighbours |
| No learned value per host | It would memorise which hosts attack |
| One graph per window, with only the hosts active in it | Later traffic cannot change earlier graphs, and memory stays small |
| Hosts are numbered inside each window, in order of appearance | The numbers then depend neither on addresses (E9) nor on other windows (E4) |
| Features are scaled after taking the logarithm | Bytes and durations differ by factors of a million, so a few huge flows would decide everything |
| Three tables, joined by flow id: flows, labels, split | The graph builder never receives a label (E5), and the window length can change without touching the flows |
| Exact duplicates are removed, near-duplicates stay | See E3 |
| The destination port is no feature | It names the attacked service, so a model could learn the port instead of the behaviour |
| Python 3.13, uv and a committed lockfile | An install gives the same versions on every machine |
| Polars and Parquet for flows, pydantic for settings and manifests | Up to 20 million flows on a laptop; files that are checked when they are read |
| PyTorch Geometric for graph models | Maintained; the alternative, DGL, had its last release in 2024 |
| Metrics are pure functions in `gnnid.common` | Training needs them for validation and may not import `gnnid.evaluation` |
| One JSON file per run in git; models and predictions stay outside, with their hash recorded | Results can be checked without storing large files |

## Where the code differs from the design document

The design was written before the first tests. Its next version should follow these rows.

| The design says | The code does | Reason |
|---|---|---|
| Python 3.11 | Python 3.13 | Current NumPy, scikit-learn and XGBoost need 3.12 or later |
| Flows arrive as a stream of objects | They arrive as typed tables | Millions of objects are too slow, and all models need the same table |
| A generator makes synthetic graphs | It makes synthetic flows | The same path is then tested from the first step |
| pandas and NetworkX | Polars and arrays | Memory and speed |
| CICFlowMeter 4.0 extracts flows | Not decided | The tool, the dataset and the features depend on each other and are chosen together |
| Every class is in training, validation and test | True for known attacks, unless a campaign is too short to be cut. A second split holds out whole campaigns | A model that must notice an unseen attack needs a class that is missing in training |
| The model without a graph sees only the features of the flow | A second one also gets host statistics | Otherwise it stays unclear whether a difference comes from the graph or from the extra information |

## Not decided yet

The dataset, the tool that extracts flows, the shared features, how to treat a simulated flood of connection
requests, and the licence.
