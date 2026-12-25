# ControlGym RL Baselines
Deep RL algorithms implementations and experiments on ControlGym

### Algorithms:
1. REINFORCE (with and without a baseline)
2. A2C
3. A3C
4. DDPG
5. TD3
6. DQN (may not work due to discrete action space)
7. TRPO
8. PPO
9. SAC

We use Diagonal Gaussian policies, as implemented in OpenAI Spinning Up, for algorithmms that have stochastic policies and are applied to continuous action spaces.

### Planned repo structure:

    controlgym-rl-baselines/
    README.md
    algorithms/
        algorithm-notes.md
        reinforce.py
        a2c.py
        a3c.py
        ddpg.py
        td3.py
        dqn.py
        trpo.py
        ppo.py
        sac.py
    eval/
        Evaluation and visualization scripts
    docs/
        algorithms.md
        networks.md
    util.py