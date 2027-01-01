"""uv run python -m gnnid.main import | run | table"""

import argparse
import sys
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

import polars as pl

from gnnid.acquisition.cic_ids2017 import CicIds2017
from gnnid.acquisition.flow_source import FlowSource
from gnnid.acquisition.synthetic import SyntheticFlows
from gnnid.acquisition.tables import AttackClass
from gnnid.evaluation.evaluator import evaluate, make_task
from gnnid.evaluation.results_table import make_table, read_runs
from gnnid.evaluation.run_record import ROOT, code_in_use, is_on_main
from gnnid.graph.split import split_held_out, split_known_attacks
from gnnid.model.detector import Detector
from gnnid.model.graph_network import GraphNetwork
from gnnid.model.lookup import BestColumn, EitherEnd, address_pair, majority_class
from gnnid.model.random_forest import (
    RandomForest,
    forest_with_host_statistics,
    forest_with_window_totals,
)

MODELS: Sequence[Callable[[], Detector]] = (
    majority_class,
    address_pair,
    EitherEnd,
    BestColumn,
    RandomForest,
    forest_with_host_statistics,
    forest_with_window_totals,
    GraphNetwork,
    lambda: GraphNetwork(messages=False),
)


def show_import(source: FlowSource) -> None:
    """Flows and connections per class and label, once the dataset has been read and checked."""
    data = source.load()
    rows = data.labels.join(data.flows.select("flow_id", "connection"), on="flow_id")
    counts = (
        rows.group_by("attack_class", "label", "is_scored")
        .agg(pl.len().alias("flows"), pl.col("connection").n_unique().alias("connections"))
        .sort("attack_class", "label")
    )
    print(f"{'flows':>12}  {'connections':>12}  {'class':<14}  label")
    for attack_class, label, is_scored, flows, connections in counts.iter_rows():
        name = label if is_scored else f"{label} (not scored)"
        print(f"{flows:>12,}  {connections:>12,}  {attack_class:<14}  {name}")


def run(seeds: Sequence[int], folder: Path) -> None:
    """The whole path on synthetic traffic: both splits, every model, every seed."""
    code = code_in_use()
    data = SyntheticFlows(seed=0).load()
    folder.mkdir(parents=True)  # this and "x" below fail instead of overwriting a run (E17)
    splits = (
        split_known_attacks(data),
        split_held_out(data, test=AttackClass.RECONNAISSANCE, validation=AttackClass.DOS),
    )
    for manifest in splits:
        task = make_task("synthetic traffic, seed 0", data, manifest)
        for seed in seeds:
            for model in MODELS:
                record, predictions = evaluate(task, model(), seed, code)
                path = folder / record.file_name
                with path.open("x", encoding="utf-8", newline="\n") as file:
                    file.write(record.model_dump_json(indent=2) + "\n")
                predictions.write_parquet(path.with_suffix(".parquet"))
                print(path)


def table(results: Path, page: Path, *, check: bool) -> int:
    runs = read_runs(results)
    elsewhere = [
        f"{run.code.commit[:7]} {run.file_name}" for run in runs if not is_on_main(run.code.commit)
    ]
    if elsewhere:
        print("Not made by a commit on main:", *elsewhere, sep="\n")
        return 1
    text = make_table(runs)
    if not check:
        page.write_text(text, encoding="utf-8", newline="\n")
    elif page.read_text(encoding="utf-8") != text:
        print(f"{page.name} does not match the stored runs. Run: uv run python -m gnnid.main table")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m gnnid.main")
    commands = parser.add_subparsers(dest="command", required=True)
    for_import = commands.add_parser("import", help="read CIC-IDS2017 and show its flows per class")
    for_import.add_argument("folder", type=Path, help="both archives unpacked")
    for_run = commands.add_parser("run", help="train and measure all models on synthetic traffic")
    for_run.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    now = datetime.now().astimezone().strftime("%Y-%m-%d-%H%M%S")
    for_run.add_argument("--folder", type=Path, default=ROOT / "outputs" / now)
    for_table = commands.add_parser("table", help="write docs/results.md from results/")
    for_table.add_argument("--check", action="store_true", help="only compare, change nothing")
    arguments = parser.parse_args()
    if arguments.command == "table":
        return table(ROOT / "results", ROOT / "docs/results.md", check=arguments.check)
    if arguments.command == "import":
        show_import(CicIds2017(arguments.folder))
        return 0
    run(arguments.seeds, arguments.folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
