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

## Run it

```
uv run python -m gnnid.main run
```

This makes synthetic traffic, trains every model on it and writes to a new folder in `outputs/`, which git
ignores: for each run a `.json` file with its settings and metrics, and a `.parquet` file with its predictions.

To store runs of a commit on `main`, copy their `.json` files to a new folder in `results/`. Then
`uv run python -m gnnid.main table` makes [docs/results.md](docs/results.md) from everything in `results/`.

A run that fails stops the command. It is in a folder `unused` inside, with its reason. Copy only that folder to `results/`
then, and start again. Read the reason first: it can contain a path of your computer, and this repository is public.

To take a stored set out of the tables, run `uv run python -m gnnid.main discard FOLDER "REASON"`. It moves the files to
`unused`. A single file works too.

To compare two models, run `uv run python -m gnnid.main compare FOLDER "MODEL" "OTHER MODEL"` on the folder in `outputs/`.
It needs the predictions of five seeds or more.

## Licence

No licence has been chosen yet, so all rights are reserved.
