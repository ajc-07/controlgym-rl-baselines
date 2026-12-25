# Evaluation Environments

Goal: use a few tasks that show where our algorithms work, struggle, and scale. ControlGym has 36 linear industrial systems and 10 PDE tasks, so the point is to choose a useful subset rather than run everything every time. [ControlGym paper](https://proceedings.mlr.press/v242/zhang24b.html)

## Environments

- **`he1` — implementation check.** A small helicopter system with 4 states, 2 actions, and only 1 observation. It is quick to simulate and has published LQG and PPO examples. The PPO result regulates three states but leaves one near -0.1, so it is a useful reference case rather than a solved toy problem. The paper's PPO setup used 64-unit actor and critic MLPs, learning rate `1e-5`, 100 iterations, 64 episodes per iteration, 100 steps per episode, 4 SGD epochs, minibatches of 5, and covariance parameter `0.05`. LQG is a model-based reference that estimates the hidden state from observation history. [ControlGym paper](https://proceedings.mlr.press/v242/zhang24b.html)
- **`convection_diffusion_reaction` (CDR) — main controlled comparison.** A linear PDE with configurable state resolution, sensor count, actuator count, noise, and physical parameters. Changing only `reaction_constant` gives a stable case (`-0.1`) and an unstable case (`+0.1`) while keeping the rest fixed. The built-in LQG controller gives us a model-based reference on the same observation stream.
- **`burgers` — nonlinear follow-up.** Tests whether results on linear CDR carry over to nonlinear advection and diffusion. Use a reduced 64-state grid for manageable runs.
- **`kuramoto_sivashinsky` — later stress test.** A harder nonlinear PDE with a fourth-order spatial term. The paper says this equation needs around 200 or more grid points for accurate solutions, and its default episode is 500 steps, so keep it out of routine runs at first.

## Rewards and return scale

ControlGym rewards are negative because these tasks minimize state and control costs. The linear environments use a negative quadratic cost in state and action. The PDE environments penalize squared distance from the target plus control effort. Higher returns, closer to zero, mean lower cost.

In the current runs, each episode has 100 steps and `training_return` and `evaluation_return` sum the raw step rewards. They are not discounted, so `gamma=0.99` affects the REINFORCE update rather than these logged returns. CDR and Burgers costs include all 64 state values and 8 control inputs. A mean cost of `10,000` per step adds up to a return near `-1,000,000`. Actions and rewards are unbounded by default, so large state values or actions can produce very negative returns.

Raw return scales differ across environments because their dynamics and cost weights differ. Compare algorithms within the same environment and settings, and use a reference controller when comparing performance across environments.

## Environment settings

Use ControlGym 1.0.0, pinned in `uv.lock`. Defaults below are from that version. The seed is passed separately for each run.

### Linear environment kwargs (`he1`)

`id="he1"` selects the task. All linear ControlGym tasks use the same remaining kwargs.

| Kwarg | Default | Meaning |
| --- | --- | --- |
| `n_steps` | `1000` | Maximum control steps per episode. |
| `sample_time` | `0.1` | Time between control actions. |
| `noise_cov` | `0.1` | Disturbance-noise covariance coefficient. |
| `random_init_state_cov` | `0.1` | Covariance coefficient for randomizing the initial state. |
| `init_state` | `None` | Initial state. `None` uses the task's saved initial state, or zero if none is saved. |
| `action_limit` | `None` | Action-space limit. `None` means unbounded. |
| `observation_limit` | `None` | Observation-space limit. `None` means unbounded. |
| `reward_limit` | `None` | Reward bound for episode truncation. `None` means unbounded. |
| `seed` | `None` | Environment random seed. |

### Shared PDE kwargs (`convection_diffusion_reaction`, `burgers`, `kuramoto_sivashinsky`)

| Kwarg | Default, CDR / Burgers / KS | Meaning |
| --- | --- | --- |
| `n_steps` | `100` / `100` / `500` | Maximum control steps per episode. |
| `domain_length` | `1.0` / `1.0` / `32 * pi` | Spatial domain length. |
| `integration_time` | `None` / `0.001` / `0.005` | Internal PDE solver step. CDR uses an analytical update. |
| `sample_time` | `0.1` / `0.05` / `0.5` | Time between control actions. When `integration_time` is used, this must be an integer multiple of it. |
| `process_noise_cov` | `0.0` / `0.0` / `0.0` | Process-noise covariance coefficient. |
| `sensor_noise_cov` | `0.25` / `0.25` / `0.25` | Observation-noise covariance coefficient. |
| `target_state` | `None` / `None` / `None` | Desired state. `None` means the zero vector. |
| `n_state` | `200` / `256` / `256` | Number of spatial state values. Must be even. |
| `n_observation` | `10` / `10` / `10` | Number of observed spatial values. |
| `n_action` | `8` / `8` / `8` | Number of continuous control inputs. |
| `control_sup_width` | `0.1` / `0.1` / `0.1` | Spatial width controlled by each action. Width times `n_action` must be at most 1. |
| `Q_weight` | `1.0` / `1.0` / `1.0` | Weight on state error in the quadratic cost. |
| `R_weight` | `1.0` / `1.0` / `1.0` | Weight on control effort in the quadratic cost. |
| `action_limit` | `None` / `None` / `None` | Action-space limit. `None` means unbounded. |
| `observation_limit` | `None` / `None` / `None` | Observation-space limit. `None` means unbounded. |
| `reward_limit` | `None` / `None` / `None` | Reward bound for episode truncation. `None` means unbounded. |
| `seed` | `None` / `None` / `None` | Environment random seed. |

### PDE-specific kwargs

| Environment | Kwarg | Default | Meaning |
| --- | --- | --- | --- |
| CDR | `init_amplitude_mean` | `1.0` | Mean amplitude of the initial profile. |
| CDR | `init_amplitude_width` | `0.2` | Uniform variation around the initial amplitude mean, plus or minus half this width. |
| CDR | `init_spread_mean` | `0.05` | Mean spatial spread of the initial profile. |
| CDR | `init_spread_width` | `0.02` | Uniform variation around the initial spread mean, plus or minus half this width. |
| CDR | `diffusivity_constant` | `0.002` | Diffusion coefficient, written as `nu` in the PDE. |
| CDR | `convective_velocity` | `0.1` | Convection speed, written as `c` in the PDE. |
| CDR | `reaction_constant` | `0.1` | Reaction coefficient, written as `r`. Positive values make the zero spatial mode grow. |
| Burgers | `init_amplitude_mean` | `1.0` | Mean amplitude of the initial profile. |
| Burgers | `init_amplitude_width` | `0.2` | Uniform variation around the initial amplitude mean, plus or minus half this width. |
| Burgers | `init_spread_mean` | `0.05` | Mean spatial spread of the initial profile. |
| Burgers | `init_spread_width` | `0.02` | Uniform variation around the initial spread mean, plus or minus half this width. |
| Burgers | `diffusivity_constant` | `0.001` | Diffusion coefficient in Burgers' equation. |
| KS | `init_amplitude_mean` | `1.0` | Mean amplitude of the initial profile. |
| KS | `init_amplitude_width` | `0.2` | Uniform variation around the initial amplitude mean, plus or minus half this width. |

### Initial run configuration

```python
ENVIRONMENTS = {
    "he1": {"id": "he1", "kwargs": {"n_steps": 100}},
    "cdr_stable": {
        "id": "convection_diffusion_reaction",
        "kwargs": {
            "n_steps": 100,
            "n_state": 64,
            "n_observation": 10,
            "n_action": 8,
            "reaction_constant": -0.1,
        },
    },
    "cdr_unstable": {
        "id": "convection_diffusion_reaction",
        "kwargs": {
            "n_steps": 100,
            "n_state": 64,
            "n_observation": 10,
            "n_action": 8,
            "reaction_constant": 0.1,
        },
    },
    "burgers": {
        "id": "burgers",
        "kwargs": {"n_steps": 100, "n_state": 64},
    },
}
```

`kuramoto_sivashinsky` is described above as a later stress test, but it is not in the current `ENVIRONMENTS` mapping and cannot be selected by `run.py` yet. Start with the same environment settings and seeds `0` through `9` across algorithms, which is also the default in `run.py`. For CDR, first compare the stable and unstable `reaction_constant` settings. Then vary one factor at a time, for example `n_observation` in `(1, 10, 64)`, `sensor_noise_cov` in `(0.0, 0.25, 1.0)`, or `n_state` in `(64, 128, 256)`. ControlGym actions are unbounded by default, so DDPG, TD3, and SAC need a consistent action scaling rule. DQN needs a documented discrete action set and should be reported separately.

## Running experiments

`run.py` handles shared experiment setup and output. It makes one job for each environment/seed pair, seeds Python, NumPy, and PyTorch, creates the training and evaluation environments, then calls `train(train_env, eval_env, config, logger)` in the selected algorithm module. Algorithm-specific training and evaluation live in that module.

```bash
uv run python eval/run.py --algorithm algorithms.reinforce --env all --num-seeds 10 --label reinforce_no_baseline --settings eval/configs/reinforce_no_baseline.json
uv run python eval/run.py --algorithm algorithms.reinforce --env all --num-seeds 10 --label reinforce_baseline --settings eval/configs/reinforce_baseline.json
uv run python eval/plot.py results/reinforce_no_baseline_20261223_232906 results/reinforce_baseline_20261223_234758 --output-dir results/combined_plots
```

`--env` accepts `all` or one name from `eval/environments.py`. `--num-seeds 10` runs seeds `0` through `9` and is the default. Seed `0` is a valid fixed seed, not a request for random seeding. Use `--seeds 3 7 12` to supply explicit seed IDs instead. The two seed options cannot be combined. `--settings` is an algorithm-specific JSON file. `--label` names the results folder, and `--output-dir` changes where results are saved. The default output directory is `results/`.

For plotting, pass the actual timestamped run folders created under `results/`. `plot.py` expects each path to contain a `config.json`. The plotting command above uses the two runs from this first REINFORCE experiment.

### REINFORCE settings

Both settings files use the same values except for `baseline`.

| Setting | Value | Meaning |
| --- | ---: | --- |
| `episodes` | `150` | Number of training episodes. |
| `gamma` | `0.99` | Discount factor used by the REINFORCE updates. |
| `learning_rate` | `0.0003` | Adam learning rate for the policy and optional value network. |
| `hidden_dim` | `64` | Width of the policy and value network hidden layers. |
| `eval_every` | `15` | Evaluate after this many training episodes. The final episode is always evaluated too. |
| `eval_episodes` | `5` | Number of episodes in each evaluation. |
| `baseline` | `true` / `false` | Whether to create and train a value-network baseline. |

REINFORCE collects one complete training episode per update. With `baseline=true`, it updates the policy using the current value baseline, then fits the value network to returns from that episode. Evaluation samples actions from the stochastic policy. For a job with seed `s`, `run.py` sets the evaluation seed to `s + 1_000_000`. Evaluation episode `i`, starting at `0`, uses `evaluation_seed + i` for the environment reset and PyTorch action sampling. The same evaluation seeds are reused at every checkpoint. Evaluation saves and restores PyTorch's RNG state so its action samples do not change the next training action sample.

### Outputs

Each run gets a timestamped folder with one subfolder per environment and seed.

```text
results/<label>_<timestamp>/
  config.json
  jobs.csv
  <environment>/seed_<seed>/
    config.json
    run.log
    training_metrics.csv
    evaluation_metrics.csv
    evaluation_episodes.csv
    checkpoint.pt
```

Training rows include episode, environment steps, episode return and length, policy loss, optional value loss, mean log standard deviation, mean and maximum action norms, maximum observation norm, worst step reward, and elapsed time. Evaluation summary rows include mean, median, and standard deviation of episode return, mean episode length, and the number of evaluation episodes. `evaluation_episodes.csv` stores each individual rollout and its seed. Checkpoints are saved at evaluation times and the latest one overwrites the previous `checkpoint.pt` for that job. `jobs.csv` records whether each job completed, and `run.log` contains any traceback.

### Plotting

`plot.py` offers three modes. **All** graphs every varying numeric metric it finds, with one x-axis choice per CSV table. It also adds a box-by-x plot wherever multiple rows share the same x value. This is the default. New numeric metrics are discovered automatically. **Recommended** graphs the hardcoded subset in `RECOMMENDED_PLOTS` near the top of `eval/plot.py`. Comment out entries there to remove them from the set. **Custom** lets you choose the CSV tables, chart types, x-axes, and metrics interactively.

### Plot field quick reference

| CSV | Field | Meaning | Logged per |
| --- | --- | --- | --- |
| All metric CSVs | `environment` | Environment name for the row. | Every row |
| All metric CSVs | `seed` | Training random seed for the run. | Every row |
| `training_metrics.csv` | `episode` | Training episode number. | Training episode |
| `training_metrics.csv` | `environment_steps` | Cumulative training interactions at the end of this episode. | Training episode |
| `training_metrics.csv` | `training_return` | Sum of rewards collected in this training episode. | Training episode |
| `training_metrics.csv` | `episode_length` | Number of environment steps in this training episode. | Training episode |
| `training_metrics.csv` | `policy_loss` | Policy update loss. Its scale and meaning can vary by algorithm. | Training episode |
| `training_metrics.csv` | `value_loss` | Value-network training loss, when the algorithm uses a value network. | Training episode |
| `training_metrics.csv` | `mean_log_std` | Mean log standard deviation of a stochastic policy. Exponentiating gives its standard deviation. | Training episode |
| `training_metrics.csv` | `mean_action_norm` | Average L2 norm of the action vectors in this episode. | Training episode |
| `training_metrics.csv` | `max_action_norm` | Largest L2 norm among the action vectors in this episode. | Training episode |
| `training_metrics.csv` | `max_state_norm` | Largest L2 norm among the observation vectors in this episode. | Training episode |
| `training_metrics.csv` | `worst_step_reward` | Lowest single-step reward in this episode. | Training episode |
| `training_metrics.csv` | `elapsed_seconds` | Wall-clock seconds since this run started. | Training episode |
| `evaluation_metrics.csv` | `episode` | Training episode number at which evaluation ran. | Evaluation checkpoint |
| `evaluation_metrics.csv` | `environment_steps` | Cumulative training interactions at the evaluation checkpoint. | Evaluation checkpoint |
| `evaluation_metrics.csv` | `evaluation_mean_return` | Mean return across the evaluation rollouts at this checkpoint. | Evaluation checkpoint |
| `evaluation_metrics.csv` | `evaluation_median_return` | Median return across the evaluation rollouts at this checkpoint. | Evaluation checkpoint |
| `evaluation_metrics.csv` | `evaluation_std_return` | Standard deviation of returns across those evaluation rollouts. | Evaluation checkpoint |
| `evaluation_metrics.csv` | `evaluation_mean_length` | Mean number of steps in the evaluation rollouts. | Evaluation checkpoint |
| `evaluation_metrics.csv` | `evaluation_episodes` | Number of evaluation rollouts used for this summary. | Evaluation checkpoint |
| `evaluation_episodes.csv` | `checkpoint_episode` | Training episode number when this individual rollout was evaluated. | Evaluation rollout |
| `evaluation_episodes.csv` | `evaluation_seed` | Seed used for this individual evaluation rollout. | Evaluation rollout |
| `evaluation_episodes.csv` | `evaluation_return` | Return from this individual evaluation rollout. | Evaluation rollout |
| `evaluation_episodes.csv` | `episode_length` | Number of steps in this evaluation rollout. | Evaluation rollout |

With the current REINFORCE settings, evaluation runs every 15 training episodes and at the final episode. Each checkpoint has five evaluation rollouts, so `evaluation_metrics.csv` gets one summary row per checkpoint and `evaluation_episodes.csv` gets five individual rows per checkpoint and training seed.

```bash
uv run python eval/plot.py results/reinforce_no_baseline_20261223_232906 results/reinforce_baseline_20261223_234758
```

With no run paths, the script prompts you to choose result folders under `results/`. The default output is `results/plots/`. Use `--output-dir` to choose another location or `--show` to open each plot after saving it.
