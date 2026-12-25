import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from networks import DiagonalGaussianPolicy, ValueNetwork
from util import discounted_returns

@torch.no_grad()
def collect_episode(env, policy):
    """
    Collect a single episode from the environment using the given policy.

    Args:
        env (controlgym.Env): The environment to interact with.
        policy (DiagonalGaussianPolicy): The policy network to use for action selection.
    Returns:
        episode_data (tuple[np.ndarray, np.ndarray, np.ndarray]): A tuple containing the collected observations, actions, and rewards.
    """
    observations = []
    actions = []
    rewards = []

    observation, _ = env.reset()
    done = False

    while not done:
        observations.append(observation) # Numpy array: (obs_dim,)

        # Convert observation to torch tensor and add batch dimension as policy expects
        obs_tensor = torch.tensor(observation, dtype=torch.float32).unsqueeze(0) # Torch tensor: (1, obs_dim)

        # Get action from policy
        action, _, _ = policy(obs_tensor) # Torch tensor: (1, action_dim)

        # Convert action to numpy array and remove batch dimension
        # Torch tensor: (1, action_dim) -> Numpy array: (action_dim,)
        action_np = action.squeeze(0).cpu().numpy()
        actions.append(action_np) # Numpy array: (action_dim,)

        # Step the environment
        next_observation, reward, terminated, truncated, _ = env.step(action_np)
        rewards.append(reward) # Numpy array: (1,)

        # Update observation and done flag
        observation = next_observation
        done = terminated or truncated

    return np.array(observations), np.array(actions), np.array(rewards) # Numpy arrays: (T, obs_dim), (T, action_dim), (T,)

def update_policy(policy, policy_optimizer, observations, actions, rewards, gamma, baseline=None):
    """
    Update the policy network using the REINFORCE algorithm.

    Args:
        policy (DiagonalGaussianPolicy): The policy network to update.
        policy_optimizer (torch.optim.Optimizer): The optimizer for updating the policy parameters.
        observations (np.ndarray): Collected observations from the episode.
        actions (np.ndarray): Collected actions from the episode.
        rewards (np.ndarray): Collected rewards from the episode.
        gamma (float): Discount factor for computing returns.
        baseline (ValueNetwork): The value network to use as a baseline.

    Returns:
        float: The policy loss used for this update.
    """
    # Compute discounted returns
    G_t = discounted_returns(rewards, gamma) # Numpy array: (T,)

    # Convert to torch tensors
    obs_tensor = torch.tensor(observations, dtype=torch.float32) # Torch tensor: (T, obs_dim)
    action_tensor = torch.tensor(actions, dtype=torch.float32) # Torch tensor: (T, action_dim)
    returns_tensor = torch.tensor(G_t, dtype=torch.float32) # Torch tensor: (T,)


    # Compute log probabilities of these actions
    log_probs = policy.log_prob(obs_tensor, action_tensor) # Torch tensor: (T,)

    if baseline is not None:
        # Compute advantages using baseline: A_t = G_t - V(s_t)
        values = baseline(obs_tensor) # Torch tensor: (T, 1)
        values = values.squeeze(1).detach() # Torch tensor: (T,)
        advantages = returns_tensor - values # Torch tensor: (T,)
    else:
        advantages = returns_tensor

    # Compute scalar loss according to REINFORCE:
    # L = -sum_t (log_prob(a_t | s_t) * (G_t - b) * gamma^t)
    loss = 0
    for t in range(len(rewards)):
        loss += -log_probs[t] * advantages[t] * (gamma ** t)

    policy_loss = loss.detach().item()

    # Backpropagation and optimization step
    policy_optimizer.zero_grad()
    loss.backward()
    policy_optimizer.step()
    return policy_loss

def update_baseline(baseline, baseline_optimizer, observations, rewards, gamma):
    """
    Update the baseline (value network) using mean squared error loss.

    Args:
        baseline (ValueNetwork): The value network to use as a baseline.
        baseline_optimizer (torch.optim.Optimizer): The optimizer for updating the baseline parameters.
        observations (np.ndarray): Collected observations from the environment.
        rewards (np.ndarray): Collected rewards from the environment.
        gamma (float): Discount factor for computing returns.

    Returns:
        value_loss (float): The value network's mean squared error for this update.
    """
    # Convert to torch tensors
    returns = discounted_returns(rewards, gamma) # Numpy array: (T,)
    obs_tensor = torch.tensor(observations, dtype=torch.float32) # Torch tensor: (T, obs_dim)
    returns_tensor = torch.tensor(returns, dtype=torch.float32) # Torch tensor: (T,)

    # Compute predicted values
    predicted_values = baseline(obs_tensor).squeeze(1) # Torch tensor: (T,)

    # Compute mean squared error loss
    loss = nn.MSELoss()(predicted_values, returns_tensor)
    value_loss = loss.detach().item()

    # Backpropagation and optimization step
    baseline_optimizer.zero_grad()
    loss.backward()
    baseline_optimizer.step()
    return value_loss

@torch.no_grad()
def evaluate_policy(policy, env, evaluation_seed, num_episodes):
    """
    Evaluate the stochastic policy on a fixed set of seeded episodes.

    Args:
        policy (DiagonalGaussianPolicy): The policy network to evaluate.
        env (controlgym.Env): The evaluation environment.
        evaluation_seed (int): Seed used to create the evaluation episodes.
        num_episodes (int): Number of evaluation episodes to run.

    Returns:
        evaluation_returns (np.ndarray): The return from each evaluation episode.
        evaluation_lengths (np.ndarray): The length of each evaluation episode.
    """
    evaluation_returns = np.zeros(num_episodes)
    evaluation_lengths = np.zeros(num_episodes)
    training_rng_state = torch.get_rng_state() # save RNG state

    try:
        for episode in range(num_episodes):
            # Recall seed is important for reproducibility, since our noise in stochastic policy generated by torch.randn_like depends on it
            episode_seed = evaluation_seed + episode # unique seed per episode
            torch.manual_seed(episode_seed) # set seed for this episode

            cumulative_reward = 0
            length = 0
            observation, info = env.reset(seed=episode_seed)

            done = False
            while not done:
                # Convert observation to torch tensor as the policy expects
                obs_tensor = torch.tensor(observation, dtype=torch.float32).unsqueeze(0)

                # Sample an action from the policy
                action, _, _ = policy(obs_tensor)
                action_np = action.squeeze(0).cpu().numpy()

                # Execute selected action and collect rewards
                observation, reward, terminated, truncated, _ = env.step(action_np)
                cumulative_reward += reward
                length += 1
                done = terminated or truncated

            evaluation_returns[episode] = cumulative_reward
            evaluation_lengths[episode] = length
    finally:
        # Restore RNG state, so training continues as before
        # Otherwise training would have different noise due to changed RNG state
        torch.set_rng_state(training_rng_state)

    return evaluation_returns, evaluation_lengths

def train(train_env, eval_env, config, logger):
    """
    Train REINFORCE for one environment and seed and log results. This function is called by run.py for each run.
    Core training loop is handwritten, Codex handled the logging part.

    Args:
        train_env (controlgym.Env): Training environment created by run.py.
        eval_env (controlgym.Env): Evaluation environment created by run.py.
        config (dict[str, Any]): Training settings, environment details, and seed.
        logger (RunLogger): Logger used to write metrics and checkpoints.

    Returns:
        None.
    """
    episodes = config["episodes"] # (int) number of episodes to train
    gamma = config["gamma"] # (float) discount factor
    hidden_dim = config["hidden_dim"] # (int) hidden layer size
    eval_every = config["eval_every"] # (int) evaluate every this many episodes
    eval_episodes = config["eval_episodes"] # (int) number of eval episodes
    use_baseline = config["baseline"] # (bool) use baseline or not

    # Get observation and action dimensions
    observation_dim = train_env.observation_space.shape[0]
    action_dim = train_env.action_space.shape[0]

    # Initialize policy and optimizer from config variables
    policy = DiagonalGaussianPolicy(observation_dim, action_dim, hidden_dim)
    policy_optimizer = torch.optim.Adam(policy.parameters(), lr=config["learning_rate"])

    # Initialize baseline if used
    baseline = None
    baseline_optimizer = None
    if use_baseline:
        # Baseline parameters are randomly initialized, which would change the RNG state
        # Reset RNG state so action_noise stays the same across runs with or without baseline
        rng_state = torch.get_rng_state()
        baseline = ValueNetwork(observation_dim, hidden_dim)
        torch.set_rng_state(rng_state)

        baseline_optimizer = torch.optim.Adam(baseline.parameters(), lr=config["learning_rate"])

    # Start training loop
    environment_steps = 0
    start_time = time.time()
    for episode in range(1, episodes + 1):
        observations, actions, rewards = collect_episode(train_env, policy)
        environment_steps += len(rewards)

        # Update the policy and optional value baseline from this episode
        policy_loss = update_policy(
            policy,
            policy_optimizer,
            observations,
            actions,
            rewards,
            gamma,
            baseline,
        )

        value_loss = None
        if baseline is not None:
            value_loss = update_baseline(
                baseline,
                baseline_optimizer,
                observations,
                rewards,
                gamma,
            )

        # Compute norms for logging per state/action
        # Recall norms just calculate the magnitude of the vectors
        # We log this for monitoring/diagnosis
        action_norms = np.linalg.norm(actions, axis=1)
        state_norms = np.linalg.norm(observations, axis=1)

        # Codex wrote the below logging part
        logger.log_training(
            {
                "episode": episode,
                "environment_steps": environment_steps,
                "training_return": float(np.sum(rewards)),
                "episode_length": len(rewards),
                "policy_loss": policy_loss,
                "value_loss": value_loss,
                "mean_log_std": float(policy.log_std.mean().detach().item()),
                "mean_action_norm": float(np.mean(action_norms)),
                "max_action_norm": float(np.max(action_norms)),
                "max_state_norm": float(np.max(state_norms)),
                "worst_step_reward": float(np.min(rewards)),
                "elapsed_seconds": time.time() - start_time,
            }
        )

        if episode % eval_every == 0 or episode == episodes:
            evaluation_seed = config["evaluation_seed"]
            evaluation_returns, evaluation_lengths = evaluate_policy(
                policy,
                eval_env,
                evaluation_seed,
                eval_episodes,
            )

            logger.log_evaluation(
                {
                    "episode": episode,
                    "environment_steps": environment_steps,
                    "evaluation_mean_return": float(np.mean(evaluation_returns)),
                    "evaluation_median_return": float(np.median(evaluation_returns)),
                    "evaluation_std_return": float(np.std(evaluation_returns)),
                    "evaluation_mean_length": float(np.mean(evaluation_lengths)),
                    "evaluation_episodes": eval_episodes,
                }
            )

            for evaluation_episode in range(eval_episodes):
                logger.log_evaluation_episode(
                    {
                        "checkpoint_episode": episode,
                        "evaluation_seed": evaluation_seed + evaluation_episode,
                        "evaluation_return": float(evaluation_returns[evaluation_episode]),
                        "episode_length": int(evaluation_lengths[evaluation_episode]),
                    }
                )

            logger.save_checkpoint(
                {
                    "episode": episode,
                    "environment_steps": environment_steps,
                    "policy_state_dict": policy.state_dict(),
                    "baseline_state_dict": (
                        baseline.state_dict() if baseline is not None else None
                    ),
                    "policy_optimizer_state_dict": policy_optimizer.state_dict(),
                    "baseline_optimizer_state_dict": (
                        baseline_optimizer.state_dict()
                        if baseline_optimizer is not None
                        else None
                    ),
                    "config": config,
                }
            )
