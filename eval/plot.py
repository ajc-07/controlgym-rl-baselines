"""Interactively plot numeric metrics saved by eval/run.py.
Codex wrote this visualization helper to keep plotting separate from the core
RL implementation.

Pass run folders as arguments. With no paths, choose from the folders in
results/. Plots save under results/plots by default. Use
--output-dir to choose another folder and --show to open each plot after
saving it.

The runner writes these CSV fields

training_metrics.csv
- environment is the environment name.
- seed is the training random seed.
- episode is the training episode number.
- environment_steps is the cumulative number of training steps.
- training_return is the sum of rewards in the training episode.
- episode_length is the number of steps in the training episode.
- policy_loss is the policy update loss, when the algorithm reports one.
- value_loss is the value function update loss, when one is used.
- mean_log_std is the mean policy log standard deviation, when reported.
- mean_action_norm is the mean L2 norm of actions in the episode.
- max_action_norm is the largest L2 norm of an action in the episode.
- max_state_norm is the largest L2 norm of an observation in the episode.
- worst_step_reward is the lowest single-step reward in the episode.
- elapsed_seconds is the time since training started.

evaluation_metrics.csv
- environment and seed identify the environment and training seed.
- episode and environment_steps identify when evaluation happened.
- evaluation_mean_return is the mean return across evaluation episodes.
- evaluation_median_return is the median return across evaluation episodes.
- evaluation_std_return is the standard deviation of those returns.
- evaluation_mean_length is the mean evaluation episode length.
- evaluation_episodes is the number of episodes used for evaluation.

evaluation_episodes.csv
- environment and seed identify the environment and training seed.
- checkpoint_episode is the training episode when the policy was evaluated.
- evaluation_seed is the seed for this evaluation episode.
- evaluation_return is the return from this evaluation episode.
- episode_length is the number of steps in this evaluation episode.

Choose recommended plots to graph each varying numeric metric over training
progress. Choose all to graph every varying numeric metric automatically.
Choose recommended to graph the hardcoded subset in RECOMMENDED_PLOTS. Comment
out entries there to remove plots from that set. Choose custom to select the CSV
tables, chart types, x-axes, and metrics yourself. The default choice is all.
Line plots show seed traces and their mean with a standard-deviation band.
Scatter plots show individual rows. Box plots compare metric distributions
across runs. Box-by-x plots compare distributions at each x value, with a
separate box for each run.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]

# Each entry is (CSV table, metric, plot type, x-axis).
# Comment out entries to remove plots from the recommended set.
RECOMMENDED_PLOTS = [
    # Main evaluation results
    ("evaluation_metrics", "evaluation_mean_return", "line", "environment_steps"),
    ("evaluation_metrics", "evaluation_median_return", "line", "environment_steps"),
    ("evaluation_metrics", "evaluation_std_return", "line", "environment_steps"),
    ("evaluation_episodes", "evaluation_return", "box_by_x", "checkpoint_episode"),
    # Training and policy behavior
    ("training_metrics", "training_return", "line", "environment_steps"),
    ("training_metrics", "mean_action_norm", "line", "environment_steps"),
    ("training_metrics", "max_action_norm", "line", "environment_steps"),
    ("training_metrics", "max_state_norm", "line", "environment_steps"),
    ("training_metrics", "worst_step_reward", "line", "environment_steps"),
    ("training_metrics", "mean_log_std", "line", "environment_steps"),
    # Optimization diagnostics
    ("training_metrics", "policy_loss", "line", "environment_steps"),
    ("training_metrics", "value_loss", "line", "environment_steps"),
    # Runtime diagnostic
    ("training_metrics", "elapsed_seconds", "line", "environment_steps"),
]


def choose(items, prompt, multiple=False):
    """Ask for one or more numbered choices."""
    print(prompt)
    for index, item in enumerate(items, 1):
        print(f"  {index}. {item}")
    hint = (
        "Choose comma-separated numbers, or enter/all: "
        if multiple else "Choose a number (enter for first): "
    )
    answer = input(hint).strip()
    if not answer:
        return items if multiple else items[0]
    if multiple and answer.lower() == "all":
        return items

    try:
        indexes = [int(value.strip()) - 1 for value in answer.split(",")]
        selected = [items[index] for index in indexes]
    except (ValueError, IndexError):
        raise ValueError("Please enter valid choice numbers.") from None
    return selected if multiple else selected[0]


def find_runs(paths):
    """Load run labels and CSV rows from result folders."""
    runs = []
    for run_dir in paths:
        config_path = run_dir / "config.json"
        if not config_path.is_file():
            raise ValueError(f"{run_dir} does not contain config.json")
        config = json.loads(config_path.read_text())
        label = config.get("label", run_dir.name)
        tables = defaultdict(list)

        for csv_path in run_dir.rglob("*.csv"):
            if csv_path.name == "jobs.csv":
                continue
            with csv_path.open(newline="") as file:
                for row in csv.DictReader(file):
                    row["_run"] = label
                    row["_environment"] = (
                        row.get("environment") or csv_path.parent.parent.name
                    )
                    row["_seed"] = row.get("seed", "")
                    tables[csv_path.stem].append(row)

        if tables:
            runs.append((label, run_dir.name, tables))
    if not runs:
        raise ValueError("No metric CSV files found in the selected run folders.")

    label_counts = defaultdict(int)
    for label, _, _ in runs:
        label_counts[label] += 1
    labeled_runs = []
    for label, folder_name, tables in runs:
        if label_counts[label] > 1:
            label = f"{label} ({folder_name})"
        for rows in tables.values():
            for row in rows:
                row["_run"] = label
        labeled_runs.append((label, tables))
    return labeled_runs


def number(value):
    """Return a finite float, or None if the CSV value is not numeric."""
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def numeric_columns(rows):
    """Find columns with at least one numeric value, excluding seed IDs."""
    columns = set().union(*(row.keys() for row in rows))
    return sorted(
        column
        for column in columns - {"seed", "evaluation_seed", "_seed"}
        if any(number(row.get(column)) is not None for row in rows)
    )


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def has_repeated_values_at_x(rows, metric, x_column):
    """Return whether any run/environment/x group has multiple y values."""
    counts = defaultdict(int)
    for row in rows:
        x_value = number(row.get(x_column))
        y_value = number(row.get(metric))
        if x_value is not None and y_value is not None:
            counts[(row["_run"], row["_environment"], x_value)] += 1
    return any(count > 1 for count in counts.values())


def make_axes(environments, title):
    """Create one plot panel for each environment."""
    columns = min(3, len(environments))
    rows = math.ceil(len(environments) / columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(5 * columns, 3.7 * rows), squeeze=False
    )
    figure.suptitle(title)
    for axis, environment in zip(axes.flat, environments):
        axis.set_title(environment)
        axis.grid(True, alpha=0.25)
    for axis in list(axes.flat)[len(environments):]:
        axis.set_visible(False)
    return figure, list(axes.flat)[:len(environments)]


def plot_metric(rows, table, metric, plot_type, x_column, output_dir, show):
    """Plot one metric, grouped by environment and run."""
    environments = sorted({row["_environment"] for row in rows})
    runs = sorted({row["_run"] for row in rows})
    palette = plt.get_cmap("tab10").colors
    colors = {run: palette[index % len(palette)] for index, run in enumerate(runs)}
    figure, axes = make_axes(environments, f"{table}: {metric}")

    for environment, axis in zip(environments, axes):
        env_rows = [row for row in rows if row["_environment"] == environment]
        if plot_type == "line":
            for run in runs:
                run_rows = [row for row in env_rows if row["_run"] == run]
                # First average repeated observations within each seed and x value.
                grouped = defaultdict(list)
                for row in run_rows:
                    x_value = number(row.get(x_column))
                    y_value = number(row.get(metric))
                    if x_value is not None and y_value is not None:
                        grouped[(row["_seed"], x_value)].append(y_value)
                by_seed = defaultdict(dict)
                for (seed, x_value), values in grouped.items():
                    by_seed[seed][x_value] = sum(values) / len(values)

                for seed_values in by_seed.values():
                    points = sorted(seed_values.items())
                    axis.plot(
                        [point[0] for point in points],
                        [point[1] for point in points],
                        color=colors[run], alpha=0.22, linewidth=1,
                    )

                x_values = sorted({x for values in by_seed.values() for x in values})
                means = []
                deviations = []
                for x_value in x_values:
                    seed_values = [values[x_value] for values in by_seed.values() if x_value in values]
                    mean = sum(seed_values) / len(seed_values)
                    deviation = math.sqrt(
                        sum((value - mean) ** 2 for value in seed_values) / len(seed_values)
                    )
                    means.append(mean)
                    deviations.append(deviation)
                if x_values:
                    axis.plot(x_values, means, color=colors[run], label=run, linewidth=2)
                    if len(by_seed) > 1:
                        axis.fill_between(
                            x_values,
                            [mean - deviation for mean, deviation in zip(means, deviations)],
                            [mean + deviation for mean, deviation in zip(means, deviations)],
                            color=colors[run], alpha=0.15,
                        )
            axis.set_xlabel(x_column)

        elif plot_type == "scatter":
            for run in runs:
                points = [
                    (number(row.get(x_column)), number(row.get(metric)))
                    for row in env_rows if row["_run"] == run
                ]
                points = [(x, y) for x, y in points if x is not None and y is not None]
                if points:
                    axis.scatter(
                        [point[0] for point in points],
                        [point[1] for point in points],
                        color=colors[run], label=run, alpha=0.55, s=18,
                    )
            axis.set_xlabel(x_column)

        elif plot_type == "box_by_x":
            grouped = defaultdict(list)
            for row in env_rows:
                x_value = number(row.get(x_column))
                y_value = number(row.get(metric))
                if x_value is not None and y_value is not None:
                    grouped[(row["_run"], x_value)].append(y_value)

            x_values = sorted({x_value for _, x_value in grouped})
            if x_values:
                gaps = [
                    right - left
                    for left, right in zip(x_values, x_values[1:])
                    if right > left
                ]
                spacing = min(gaps) if gaps else 1.0
                box_width = 0.7 * spacing / max(len(runs), 1)
                legend_runs = []

                for x_value in x_values:
                    for run_index, run in enumerate(runs):
                        values = grouped.get((run, x_value), [])
                        if not values:
                            continue
                        offset = (run_index - (len(runs) - 1) / 2) * box_width
                        box = axis.boxplot(
                            [values],
                            positions=[x_value + offset],
                            widths=box_width * 0.8,
                            patch_artist=True,
                            manage_ticks=False,
                            showfliers=True,
                        )
                        box["boxes"][0].set_facecolor(colors[run])
                        box["boxes"][0].set_alpha(0.3)
                        box["boxes"][0].set_edgecolor(colors[run])
                        box["medians"][0].set_color(colors[run])
                        for whisker in box["whiskers"]:
                            whisker.set_color(colors[run])
                        for cap in box["caps"]:
                            cap.set_color(colors[run])
                        for flier in box["fliers"]:
                            flier.set_markeredgecolor(colors[run])
                        if run not in legend_runs:
                            legend_runs.append(run)

                axis.set_xticks(x_values)
                axis.set_xticklabels([
                    str(int(value)) if value.is_integer() else f"{value:g}"
                    for value in x_values
                ])
                axis.set_xlabel(x_column)
                if legend_runs:
                    axis.legend(handles=[
                        Patch(
                            facecolor=colors[run],
                            edgecolor=colors[run],
                            alpha=0.3,
                            label=run,
                        )
                        for run in legend_runs
                    ])

        else:
            values_by_run = []
            labels = []
            for run in runs:
                values = [
                    number(row.get(metric)) for row in env_rows if row["_run"] == run
                ]
                values = [value for value in values if value is not None]
                if values:
                    values_by_run.append(values)
                    labels.append(run)
            if values_by_run:
                axis.boxplot(values_by_run)
                axis.set_xticks(range(1, len(labels) + 1), labels, rotation=20)

        axis.set_ylabel(metric)
        if plot_type not in ("box", "box_by_x") and axis.get_legend_handles_labels()[0]:
            axis.legend()

    figure.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{safe_name(table)}_{plot_type}_{safe_name(metric)}.png"
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    print(f"Saved {output_path}")
    if show:
        plt.show()
    plt.close(figure)


def make_all_plots(loaded_runs, output_dir, show):
    """Plot every varying numeric metric over training progress."""
    plots = []
    tables = sorted(set().union(*(run_tables.keys() for _, run_tables in loaded_runs)))
    progress_columns = {"environment_steps", "episode", "checkpoint_episode"}

    for table in tables:
        rows = [row for _, run_tables in loaded_runs for row in run_tables.get(table, [])]
        columns = numeric_columns(rows)
        x_column = next(
            (column for column in ("environment_steps", "checkpoint_episode", "episode")
             if column in columns),
            None,
        )
        if x_column is None:
            print(f"Skipping {table}, no training progress column was found.")
            continue

        metrics = []
        for column in columns:
            if column in progress_columns or column == "evaluation_episodes":
                continue
            values = {number(row.get(column)) for row in rows}
            values.discard(None)
            if len(values) > 1:
                metrics.append(column)

        for metric in metrics:
            plots.append((rows, table, metric, "line", x_column))
            if has_repeated_values_at_x(rows, metric, x_column):
                plots.append((rows, table, metric, "box_by_x", x_column))

    if not plots:
        print("No varying numeric metrics were found to plot.")
        return

    print(f"Generating {len(plots)} all-mode plots.")
    for rows, table, metric, plot_type, x_column in plots:
        plot_metric(rows, table, metric, plot_type, x_column, output_dir, show)


def make_recommended_plots(loaded_runs, output_dir, show):
    """Plot only the metrics listed in RECOMMENDED_PLOTS."""
    table_rows = defaultdict(list)
    for _, run_tables in loaded_runs:
        for table, rows in run_tables.items():
            table_rows[table].extend(rows)

    plots = []
    for table, metric, plot_type, x_column in RECOMMENDED_PLOTS:
        rows = table_rows.get(table, [])
        if not rows:
            continue
        available_columns = numeric_columns(rows)
        if metric not in available_columns or x_column not in available_columns:
            print(f"Skipping {table}/{metric}, required numeric data is unavailable.")
            continue
        plots.append((rows, table, metric, plot_type, x_column))

    if not plots:
        print("No recommended plots have the required numeric data.")
        return

    print(f"Generating {len(plots)} recommended plots.")
    for rows, table, metric, plot_type, x_column in plots:
        plot_metric(rows, table, metric, plot_type, x_column, output_dir, show)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path, help="Run folders under results/")
    parser.add_argument("--output-dir", type=Path, help="Where to save plots")
    parser.add_argument("--show", action="store_true", help="Show each plot after saving")
    args = parser.parse_args()

    paths = [path.expanduser().resolve() for path in args.runs]
    if not paths:
        # With no paths, find result folders and ask which ones to compare.
        results_dir = ROOT / "results"
        if not results_dir.is_dir():
            parser.error(f"Results folder not found: {results_dir}")
        paths = sorted(path for path in results_dir.iterdir() if (path / "config.json").is_file())
        if not paths:
            parser.error(f"No run folders with config.json found in {results_dir}")
        try:
            paths = choose(paths, "Choose run folders to compare:", multiple=True)
        except (ValueError, EOFError) as error:
            parser.error(str(error))

    try:
        # Read the selected runs and ask which logged metrics to graph.
        loaded_runs = find_runs(paths)
        output_dir = (
            args.output_dir.expanduser()
            if args.output_dir
            else ROOT / "results" / "plots"
        )

        plot_mode = choose(
            ["all", "recommended", "custom"],
            "Choose a plotting mode (default all):",
        )
        if plot_mode == "all":
            make_all_plots(loaded_runs, output_dir, args.show)
        elif plot_mode == "recommended":
            make_recommended_plots(loaded_runs, output_dir, args.show)
        else:
            available_tables = sorted(
                set().union(*(tables.keys() for _, tables in loaded_runs))
            )
            tables = choose(available_tables, "Choose CSV tables to plot:", multiple=True)

            # Make one plot for each selected metric in each selected CSV table.
            for table in tables:
                rows = [row for _, run_tables in loaded_runs for row in run_tables.get(table, [])]
                columns = numeric_columns(rows)
                if not columns:
                    print(f"Skipping {table}, it has no numeric columns.")
                    continue
                plot_type = choose(
                    ["line", "scatter", "box", "box_by_x"],
                    f"Plot type for {table}:",
                )
                x_column = None
                if plot_type != "box":
                    x_column = choose(columns, f"X axis for {table}:")
                metrics = [column for column in columns if column != x_column]
                if not metrics:
                    print(f"Skipping {table}, it has no other numeric metrics.")
                    continue
                selected_metrics = choose(metrics, f"Metrics for {table}:", multiple=True)
                for metric in selected_metrics:
                    if plot_type == "box_by_x" and not has_repeated_values_at_x(
                        rows, metric, x_column
                    ):
                        print(
                            f"Skipping {table}/{metric}, "
                            "no repeated values at each x value."
                        )
                        continue
                    plot_metric(rows, table, metric, plot_type, x_column, output_dir, args.show)
    except (OSError, ValueError, json.JSONDecodeError, EOFError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
