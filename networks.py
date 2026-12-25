import numpy as np
import torch
import torch.nn as nn

class DiagonalGaussianPolicy(nn.Module):
    """
    Diagonal Gaussian Policy network for stochastic algorithms and continuous action spaces.
        MLP to output mean, and log_std is a learnable parameter. Both are trained via loss from the algorithm.
        Then sample from the diagonal Gaussian distribution with those parameters to get the action.
    """
    def __init__(self, obs_dim, action_dim, hidden_dim=64):
        """
        Initialize the Diagonal Gaussian Policy network.
        """
        super().__init__()

        # Simple MLP to output the mean
        self.mean_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

        # log_std is a learnable parameter, optimized by the algorithm's loss
        # Note that we use log_std instead of std to make sure std > 0
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, obs):
        """
        Forward pass of the Diagonal Gaussian Policy network.

        As described in OAI Spinning Up, we sample as such:
            a = mean + std * N(0, 1)

        Args:
            obs (torch.Tensor): Observation tensor.
        Returns:
            action (torch.Tensor): Sampled action tensor.
            mean (torch.Tensor): Mean tensor.
            std (torch.Tensor): Standard deviation tensor.
        """
        mean = self.mean_net(obs) # Shape (batch_size, action_dim)
        std = torch.exp(self.log_std) # Shape (action_dim,), same across batch independent of obs

        # randn_like creates tensor exactly like mean, but filled with N(0, 1) samples
        # Detach to treat action as a constant instead of a variable for optimization
        action = (mean + std * torch.randn_like(mean)).detach() # Shape (batch_size, action_dim)
        return action, mean, std

    def log_prob(self, obs, action):
        """
        Compute the log probablity of an action given an observation. Used for training.

        The log probability of a diagonal Gaussian distribution is given by:
        log_prob(a | obs) = sum_i [
            -0.5 * ((a_i - mean_i(obs)) / std_i)**2
            - log(std_i)
            - 0.5 * log(2*pi)
        ]

        Sum over action dimensions

        Args:
            obs (torch.Tensor): Observation tensor.
            action (torch.Tensor): Action tensor.

        Returns:
            log_prob (torch.Tensor): Log probability tensor.
        """
        mean = self.mean_net(obs) # Shape (batch_size, action_dim)
        std = torch.exp(self.log_std) # Shape (action_dim,), same across batch independent of obs
        var = std ** 2 # Shape (action_dim,)

        # Compute log probability, this equation returns shape (batch_size, action_dim)
        log_prob = -0.5 * ((action - mean) ** 2 / var) - torch.log(std) - 0.5 * np.log(2 * np.pi)

        # Sum over action dimensions to get shape (batch_size,)
        return log_prob.sum(dim=-1)

class ValueNetwork(nn.Module):
    """
    Value Network for estimating state values. Used as a baseline in REINFORCE.
    """
    def __init__(self, obs_dim, hidden_dim=64):
        """
        Initialize the Value Network.
        """
        super().__init__()
        self.value_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1) # Output is a single value
        )

    def forward(self, obs):
        """
        Forward pass of the Value Network.

        Args:
            obs (torch.Tensor): Observation tensor.
        Returns:
            value (torch.Tensor): Estimated state value tensor.
        """
        return self.value_net(obs) # Shape (batch_size, 1)
