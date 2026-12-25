import numpy as np


def discounted_returns(rewards, gamma):
    """
    Compute discounted returns for a sequence of rewards.

    Args:
        rewards (np.ndarray): Sequence of rewards.
        gamma (float): Discount factor.
    Returns:
        G_t (np.ndarray): Sequence of discounted returns.
    """
    rewards = np.asarray(rewards, dtype=np.float32)
    returns = np.empty_like(rewards)
    running_return = 0.0
    for t in range(len(rewards) - 1, -1, -1): # Compute recursively in reverse order for efficiency
        running_return = rewards[t] + gamma * running_return
        returns[t] = running_return
    return returns


def make_env(env_name, seed=None, **kwargs):
    """
    Create a ControlGym environment with the specified name and seed.

    Args:
        env_name (str): ControlGym environment ID.
        seed (int, optional): Random seed passed to the environment constructor.
        **kwargs: Additional environment settings.

    Returns:
        env (controlgym.Env): The created ControlGym environment.
    """
    import controlgym as cgym

    if seed is not None:
        kwargs["seed"] = seed
    return cgym.make(env_name, **kwargs)
