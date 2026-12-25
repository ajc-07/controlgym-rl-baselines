"""Run an algorithm module across selected ControlGym environments and seeds."""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib
import json
import random
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVALUATION_SEED_OFFSET = 1_000_000
sys.path.insert(0, str(ROOT))

from eval.environments import ENVIRONMENTS  # noqa: E402
from util import make_env  # noqa: E402


def seed_random_generators(seed):
    """Set Python, NumPy, and PyTorch random generators to the given seed."""
    random.seed(seed)
    np.random.seed(seed)

    import torch

    torch.manual_seed(seed)


class RunLogger:
    """Write metric rows and checkpoints for one job."""

    def __init__(self, output_dir, environment_name, seed):
        self.output_dir = Path(output_dir)
        self.environment_name = environment_name
        self.seed = seed
        self.files = {}
        self.writers = {}

    def _write_row(self, filename, metrics, required):
        missing_required = set(required) - set(metrics)
        if missing_required:
            raise ValueError(
                f"Metrics for {filename} are missing {sorted(missing_required)}"
            )
        row = {
            "environment": self.environment_name,
            "seed": self.seed,
            **metrics,
        }
        if filename not in self.writers:
            file = (self.output_dir / filename).open("w", newline="")
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            self.files[filename] = file
            self.writers[filename] = writer

        writer = self.writers[filename]
        missing_columns = set(row) - set(writer.fieldnames)
        if missing_columns:
            raise ValueError(
                f"New columns for {filename} after logging began: {sorted(missing_columns)}"
            )
        writer.writerow(row)
        self.files[filename].flush()

    def log_training(self, metrics):
        """Write one training row, including algorithm-specific metrics like losses."""
        self._write_row(
            "training_metrics.csv",
            metrics,
            {"episode", "environment_steps", "training_return", "episode_length"},
        )

    def log_evaluation(self, metrics):
        """Write one evaluation row at a training checkpoint."""
        self._write_row(
            "evaluation_metrics.csv",
            metrics,
            {
                "episode",
                "environment_steps",
                "evaluation_mean_return",
                "evaluation_median_return",
                "evaluation_std_return",
                "evaluation_mean_length",
                "evaluation_episodes",
            },
        )

    def log_evaluation_episode(self, metrics):
        """Write one raw evaluation rollout so outlier seeds can be inspected."""
        self._write_row(
            "evaluation_episodes.csv",
            metrics,
            {
                "checkpoint_episode",
                "evaluation_seed",
                "evaluation_return",
                "episode_length",
            },
        )

    def save_checkpoint(self, state):
        """Save an algorithm-provided checkpoint payload."""
        import torch

        torch.save(state, self.output_dir / "checkpoint.pt")

    def close(self):
        for file in self.files.values():
            file.close()


def load_trainer(module_name):
    """Import an algorithm module that exposes train(env, eval_env, config, logger)."""
    module = importlib.import_module(module_name)
    trainer = getattr(module, "train", None)
    if not callable(trainer):
        raise AttributeError(f"{module_name} must define a callable train function")
    return module


def run_job(trainer, run_dir, environment_name, environment, seed, settings):
    """Run one environment/seed combination from setup through cleanup.

    This is where a single job's random generators are set, its training and
    evaluation environments are created, and the algorithm's train function is called.
    """
    job_dir = Path(run_dir) / environment_name / f"seed_{seed}"
    job_dir.mkdir(parents=True)
    # Give evaluation its own repeatable random stream, separate from training.
    evaluation_seed = seed + EVALUATION_SEED_OFFSET
    config = {
        **settings,
        "environment_name": environment_name,
        "environment": environment,
        "seed": seed,
        "evaluation_seed": evaluation_seed,
        "output_dir": str(job_dir),
    }
    (job_dir / "config.json").write_text(json.dumps(config, indent=2))

    log_path = job_dir / "run.log"
    logger = RunLogger(job_dir, environment_name, seed)
    train_env = None
    eval_env = None
    status = "completed"

    with log_path.open("w") as log_file:
        with contextlib.redirect_stdout(log_file), contextlib.redirect_stderr(log_file):
            try:
                seed_random_generators(seed)
                env_id = environment["id"]
                env_kwargs = environment["kwargs"]
                train_env = make_env(env_id, seed=seed, **env_kwargs)
                eval_env = make_env(env_id, seed=evaluation_seed, **env_kwargs)
                trainer.train(train_env, eval_env, config, logger)
            except Exception as error:
                status = f"failed ({type(error).__name__})"
                traceback.print_exc()
            finally:
                if train_env is not None:
                    train_env.close()
                if eval_env is not None:
                    eval_env.close()
                logger.close()

    return status, log_path


def main():
    # 1. Read the shared choices for this whole experiment from the command line.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--algorithm",
        required=True,
        help="Import path for an algorithm module, such as algorithms.reinforce",
    )
    parser.add_argument("--env", choices=("all", *ENVIRONMENTS), default="all")
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument(
        "--num-seeds",
        type=int,
        default=10,
        help="Number of consecutive seeds starting at 0 (default: 10)",
    )
    seed_group.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Explicit seed IDs to run instead of --num-seeds",
    )
    parser.add_argument("--label", help="Name shown in results and plots")
    parser.add_argument("--settings", type=Path, help="Optional JSON settings file")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.num_seeds < 1:
        parser.error("--num-seeds must be at least 1")
    seeds = args.seeds if args.seeds is not None else list(range(args.num_seeds))

    # 2. Load the chosen algorithm module once. It must provide a train function
    #    that run_job can call for each environment and seed.
    try:
        trainer = load_trainer(args.algorithm)
    except (ImportError, AttributeError) as error:
        parser.error(str(error))

    # 3. Read the algorithm settings. These values are passed through to train()
    #    without run.py needing to understand what each algorithm setting means.
    try:
        settings = json.loads(args.settings.read_text()) if args.settings else {}
    except (OSError, json.JSONDecodeError) as error:
        parser.error(f"Could not read settings: {error}")
    if not isinstance(settings, dict):
        parser.error("--settings must contain a JSON object")

    # 4. Pick the environment names, create a unique results folder, and save a
    #    top-level record of what this whole experiment is meant to run.
    env_names = list(ENVIRONMENTS) if args.env == "all" else [args.env]
    label = args.label or args.algorithm.rsplit(".", 1)[-1]
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir.expanduser().resolve() / f"{label}_{stamp}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "label": label,
                "algorithm": args.algorithm,
                "environments": env_names,
                "seeds": seeds,
                "settings": settings,
            },
            indent=2,
        )
    )

    # 5. Run one job for every selected environment/seed pair. run_job() handles
    #    per-job random-generator setup, environment creation, trainer invocation,
    #    and cleanup.
    #    This loop records each job's result so one ordinary Python error does
    #    not prevent later jobs from being attempted.
    failed = 0
    status_path = run_dir / "jobs.csv"
    with status_path.open("w", newline="") as status_file:
        writer = csv.DictWriter(
            status_file, fieldnames=["environment", "seed", "status", "log"]
        )
        writer.writeheader()

        for environment_name in env_names:
            for seed in seeds:
                print(f"Running {label} on {environment_name}, seed {seed}", flush=True)
                status, log_path = run_job(
                    trainer,
                    run_dir,
                    environment_name,
                    ENVIRONMENTS[environment_name],
                    seed,
                    settings,
                )
                writer.writerow(
                    {
                        "environment": environment_name,
                        "seed": seed,
                        "status": status,
                        "log": str(log_path),
                    }
                )
                status_file.flush()
                failed += status != "completed"
                print(f"  {status}", flush=True)

    # 6. Report the results folder and return a failing exit code if any job
    #    failed. The detailed traceback for a failed job is in its run.log.
    print(f"Results folder: {run_dir}")
    if failed:
        raise SystemExit(f"{failed} job(s) failed. Check jobs.csv and each run.log.")


if __name__ == "__main__":
    main()
