### REINFORCE

1. Initialize the policy parameters $\theta$.
2. Collect a complete trajectory using the current policy, recording $(s_t,a_t,r_t)$.
3. For each timestep, compute the return from that timestep onward:
   $$
   G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k.
   $$
4. The objective REINFORCE maximizes is the expected discounted return:
   $$
   J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_{t=0}^{T-1}\gamma^t r_t\right].
   $$
   Its policy-gradient theorem gives
   $$
   \nabla_\theta J(\theta)
   =\mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_{t=0}^{T-1}\gamma^tG_t\nabla_\theta\log\pi_\theta(a_t|s_t)\right].
   $$
5. For a collected trajectory, estimate this gradient by
   $$
   \hat g=\sum_{t=0}^{T-1}\gamma^tG_t\nabla_\theta\log\pi_\theta(a_t|s_t).
   $$
   Apply one policy update after the trajectory:
   $$
   \theta\leftarrow\theta+\alpha\hat g.
   $$
   When using a gradient-descent optimizer, use the following sampled policy loss:
   $$
   L_{\mathrm{PG}}(\theta)=-\sum_{t=0}^{T-1}\gamma^tG_t\log\pi_\theta(a_t|s_t).
   $$
   This is not the actual negative expected return $-J(\theta)$. For the collected trajectory, its gradient is $-\hat g$; averaging over trajectories gives $-\nabla_\theta J(\theta)$. Thus minimizing it implements the REINFORCE update.
6. With a value baseline $V_\phi(s_t)$, define $A_t=G_t-V_\phi(s_t)$ and replace $G_t$ with $A_t$ in both the policy-gradient estimate and $L_{\mathrm{PG}}$. Train the baseline separately with
   $$
   L_V(\phi)=\frac{1}{T}\sum_{t=0}^{T-1}\left(V_\phi(s_t)-G_t\right)^2.
   $$
7. Repeat until convergence or for a fixed number of episodes.
