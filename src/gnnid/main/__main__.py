"""uv run python -m gnnid.main import | run | compare | discard | table"""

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
from gnnid.evaluation.comparison import compare_runs
from gnnid.evaluation.evaluator import Task, describe, evaluate, make_task
from gnnid.evaluation.results_table import make_table, read_runs, read_unused
from gnnid.evaluation.run_record import (
    ROOT,
    Code,
    UnusedRun,
    code_in_use,
    discard,
    is_on_main,
    store,
)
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
    if len(set(seeds)) < len(seeds):
        raise ValueError(f"a seed is given twice: {seeds}")
    code = code_in_use()
    data = SyntheticFlows(seed=0).load()
    folder.mkdir(parents=True)  # this fails instead of adding to the runs of another command
    splits = (
        split_known_attacks(data),
        split_held_out(data, test=AttackClass.RECONNAISSANCE, validation=AttackClass.DOS),
    )
    for manifest in splits:
        task = make_task("synthetic traffic, seed 0", data, manifest)
        for seed in seeds:
            for model in MODELS:
                print(_run_one(task, model(), seed, code, folder))


def _run_one(task: Task, model: Detector, seed: int, code: Code, folder: Path) -> Path:
    """Store the run, or why there is none. A run that is killed leaves its first file behind."""
    attempt = describe(task, model, seed, code)
    unused = store(UnusedRun(reason="It did not finish.", run=attempt), folder)
    try:
        record, predictions = evaluate(task, model, seed, code)
        predictions.write_parquet((folder / record.file_name).with_suffix(".parquet"))
        path = store(record, folder)
    except BaseException as error:
        reason = f"It failed. {type(error).__name__}: {error}"
        store(UnusedRun(reason=reason, run=attempt), folder, replace=True)
        raise
    unused.unlink()
    return path


def compare(folder: Path, first: str, second: str) -> None:
    """The difference of two models on every split, from the files that `run` wrote to a folder."""
    runs = read_runs(folder)
    if missing := {first, second} - {run.model for run in runs}:
        raise ValueError(f"no runs of {sorted(missing)}, only of {sorted({r.model for r in runs})}")
    runs = [run for run in runs if run.model in {first, second}]
    for data, split in sorted({(run.data, run.split) for run in runs}):
        of_split = [run for run in runs if (run.data, run.split) == (data, split)]
        found = compare_runs(
            [run for run in of_split if run.model == first],
            [run for run in of_split if run.model == second],
            folder,
        )
        print(
            f"{data}, {split}: {first} minus {second} = {found.difference:+.4f}, "
            f"95 % interval {found.low:+.4f} to {found.high:+.4f}, "
            f"{found.stretches_with_attacks} of {found.stretches} stretches have attacks, "
            f"{found.verdict(first, second)}"
        )


def table(results: Path, page: Path, *, check: bool) -> int:
    runs = read_runs(results)
    elsewhere = [
        f"{run.code.commit[:7]} {run.file_name}" for run in runs if not is_on_main(run.code.commit)
    ]
    if elsewhere:
        print("Not made by a commit on main:", *elsewhere, sep="\n")
        return 1
    text = make_table(runs, read_unused(results))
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
    for_compare = commands.add_parser("compare", help="compare two models that `run` measured")
    for_compare.add_argument("folder", type=Path, help="where `run` wrote its files")
    for_compare.add_argument("first", help="name of a model, as in the results")
    for_compare.add_argument("second")
    for_discard = commands.add_parser("discard", help="keep stored runs out of every table")
    for_discard.add_argument("runs", type=Path, help="a .json file, or a folder with such files")
    for_discard.add_argument("reason", help="a mistake in the code, the data or the settings")
    arguments = parser.parse_args()
    if arguments.command == "table":
        return table(ROOT / "results", ROOT / "docs/results.md", check=arguments.check)
    if arguments.command == "import":
        show_import(CicIds2017(arguments.folder))
        return 0
    if arguments.command == "compare":
        compare(arguments.folder, arguments.first, arguments.second)
        return 0
    if arguments.command == "discard":
        discard(arguments.runs, arguments.reason)
        return 0
    run(arguments.seeds, arguments.folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
