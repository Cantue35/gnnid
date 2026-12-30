# gnnid

Detects network attacks in recorded network flows. Hosts become nodes and flows become edges of a graph, and a
graph neural network labels every flow as benign or as a class of attack. The project compares this honestly
with models that see no graph. "The graph does not help" is a possible answer.

This is a student project in an early stage. It reads recorded or simulated traffic only. It does not capture or
block live traffic.

## Install and check

You need Git and [uv](https://docs.astral.sh/uv/getting-started/installation/), on Windows, Linux or a Mac with
an M chip. uv installs Python and everything else.

```
uv sync
uv run tools/check.py
```

The second command runs every check that CI runs.

## Licence

No licence has been chosen yet, so all rights are reserved.
