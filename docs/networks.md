# Network Architecture
Descriptions of the network architectures, whether for policies or value functions, used in the algorithms implemented in this repo.
## Diagonal Gaussian Policy
Standard stochastic policy for continuous action spaces. As described in [OAI Spinning Up](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html).

Note that we do not evaluate the policy based on just the mean (though ControlGym's PPO implementation does) because in practice the policy would be stochastic. Variance is accounted for by controlling the random seeds used.

### Inference:
1. MLP trained to output a mean vector $\mu(s)$ for each action dimension given a state $s$.
2. Learnable vector $\rho=\log\sigma$, with one standard deviation per action dimension, shared across states.
3. Sample from a diagonal Gaussian distribution with mean $\mu(s)$ and standard deviation $\sigma$ to get the action $a$.

### Training:
Usually updated via policy gradient methods, as some function of the gradient of the log probability of the sampled action with respect to the policy parameters $\theta$:
$$
\theta \leftarrow \theta + \alpha \sum_{t=0}^{T-1} f(\nabla_\theta\log\pi_\theta(a_t|s_t))
$$

#### How MLP and $\rho$ are updated:
Given a state $s_t$ and sampled action $a_t$, the diagonal Gaussian policy treats each action dimension as conditionally independent. Thus, by definition:
$$
\pi_\theta(a_t|s_t)=\prod_{i=1}^{d_a}\frac{1}{\sqrt{2\pi}\sigma_i}\exp\left(-\frac{(a_{t,i}-\mu_i(s_t))^2}{2\sigma_i^2}\right).
$$
Note this $\pi$ in the equation is the constant, not the policy function.

Taking the logarithm converts the product into a sum:
$$
\log\pi_\theta(a_t|s_t)=\sum_{i=1}^{d_a}\left[-\frac{(a_{t,i}-\mu_i(s_t))^2}{2\sigma_i^2}-\rho_i-\frac{1}{2}\log(2\pi)\right],
$$
where $\sigma_i=e^{\rho_i}$.

The policy parameters $\theta=(\theta_\mu,\rho)$ consist of the mean MLP weights and biases $\theta_\mu$ and the learnable log-standard-deviation vector $\rho$.

Holding $a_t$ and $s_t$ constant, the policy gradient contains both components:
$$
\nabla_\theta\log\pi_\theta(a_t|s_t)=
\begin{pmatrix}
\nabla_{\theta_\mu}\log\pi_\theta(a_t|s_t)\\
\nabla_\rho\log\pi_\theta(a_t|s_t)
\end{pmatrix}.
$$

By the chain rule through the mean MLP,
$$
\nabla_{\theta_\mu}\log\pi_\theta
=\sum_{i=1}^{d_a}\frac{a_{t,i}-\mu_i(s_t)}{\sigma_i^2}\nabla_{\theta_\mu}\mu_i(s_t).
$$

For each log-standard-deviation parameter,
$$
\frac{\partial\log\pi_\theta}{\partial\rho_i}
=\frac{(a_{t,i}-\mu_i(s_t))^2}{\sigma_i^2}-1.
$$

Both sets of parameters are updated simultaneously through the same policy gradient update.

PyTorch autograd computes both gradient components automatically. The sampled action must be detached from the computational graph so that it is held constant during differentiation, while both the mean MLP parameters and $\rho$ remain trainable.
