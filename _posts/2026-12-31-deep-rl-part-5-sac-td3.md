---
title: "Deep RL, part 5: SAC and TD3, continuous control that actually works"
date: 2026-12-31 19:52:00 +0100
categories: [Machine Learning, Reinforcement Learning]
tags: [reinforcement-learning, sac, td3, continuous-control, pytorch]
description: "Soft Actor-Critic and TD3 explained: the off-policy actor-critic recipe for continuous actions, twin critics, target smoothing, entropy regularisation and automatic temperature, the algorithms step by step, a PyTorch implementation of both that solves Pendulum, hand-computed targets, and the companies using them."
math: true
---

Fifth post of the [deep RL series]({% post_url 2026-12-31-deep-rl-part-1-q-learning %}). [DQN]({% post_url 2026-12-31-deep-rl-part-2-dqn %}) was sample-efficient but could not handle continuous actions. [PPO]({% post_url 2026-12-31-deep-rl-part-4-ppo %}) handles any action space but throws data away. SAC and TD3 are the two algorithms that give you both: off-policy learning with a replay buffer, and a continuous actor. They are what you reach for when a robot, a chemical process or a real customer makes every environment step expensive.

## 1. DQN's machinery for continuous actions

The trouble with continuous actions is the $$\max_{a'} Q(s', a')$$ in the Bellman target. You cannot enumerate the actions of a robot arm. **DDPG** (Lillicrap et al. 2016) replaced the max with an **actor** $$\mu_\theta(s)$$, a network trained to output the action that maximises the critic:

$$
y = r + \gamma \, Q_{\phi^-}\!\big(s', \mu_{\theta^-}(s')\big), \qquad
\nabla_\theta J \approx \mathbb{E}\big[ \nabla_a Q_\phi(s, a)\big|_{a = \mu_\theta(s)} \nabla_\theta \mu_\theta(s) \big]
$$

Replay buffer, target networks, off-policy updates: everything from DQN carries over, and the actor update is just gradient ascent on the critic's output with respect to the action, backpropagated into the actor. DDPG worked on paper and was notoriously brittle in practice. The two algorithms in this post are the fixes.

## 2. TD3: three fixes for DDPG

TD3, Twin Delayed DDPG (Fujimoto, van Hoof and Meger 2018), diagnosed DDPG's instability as **overestimation**: the actor is trained to find actions where the critic is high, and it is very good at finding actions where the critic is *wrongly* high. The policy exploits the critic's errors, the errors propagate through bootstrapping, and the whole thing drifts. Three changes:

1. **Clipped double Q.** Two critics $$Q_{\phi_1}, Q_{\phi_2}$$, and the target uses the **minimum** of the two target critics. Two independent errors are unlikely to both be high at the same action, so the min is a pessimistic estimate, which cancels the actor's optimism.
2. **Target policy smoothing.** Add clipped noise to the target action: $$a' = \mu_{\theta^-}(s') + \text{clip}(\epsilon, -c, c)$$. The critic is then fitted to the value of a small neighbourhood of actions rather than a single point, which stops it from developing narrow peaks the actor could exploit.
3. **Delayed policy updates.** Update the actor and the target networks once every $$d$$ critic updates, typically $$d = 2$$. The actor sees a more settled critic.

$$
y = r + \gamma \min_{i = 1, 2} Q_{\phi_i^-}\!\big(s', \mu_{\theta^-}(s') + \text{clip}(\epsilon, -c, c)\big)
$$

### 2.1 The algorithm step by step

- *Initialise*: actor $$\mu_\theta$$, critics $$Q_{\phi_1}, Q_{\phi_2}$$, target copies of all three, empty buffer. For the first few thousand steps act uniformly at random to fill the buffer.
- *Each environment step*: act with $$a = \text{clip}(\mu_\theta(s) + \mathcal{N}(0, \sigma), -a_\max, a_\max)$$, store $$(s, a, r, s', \text{done})$$.
- *Each gradient step* (one per environment step):
  1. Sample a minibatch.
  2. **Target action with smoothing**: $$a' = \text{clip}(\mu_{\theta^-}(s') + \text{clip}(\epsilon, -c, c))$$ with $$\epsilon \sim \mathcal{N}(0, \tilde{\sigma})$$.
  3. **Target**: $$y = r + \gamma (1 - \text{done}) \min_i Q_{\phi_i^-}(s', a')$$.
  4. **Critic step** on $$\sum_i (Q_{\phi_i}(s, a) - y)^2$$.
  5. **Every $$d$$ steps**: actor step on $$-Q_{\phi_1}(s, \mu_\theta(s))$$, then soft-update all three targets.

### 2.2 The code

```python
class TwinQ(nn.Module):
    """Two independent Q networks; the target uses the smaller of the two."""

    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1)
        self.q2 = mlp(obs_dim + act_dim, 1)

    def forward(self, s, a):
        sa = torch.cat([s, a], dim=-1)
        return self.q1(sa).squeeze(-1), self.q2(sa).squeeze(-1)


class DeterministicActor(nn.Module):
    def __init__(self, obs_dim, act_dim, act_limit):
        super().__init__()
        self.net = mlp(obs_dim, act_dim)
        self.act_limit = act_limit

    def forward(self, s):
        return torch.tanh(self.net(s)) * self.act_limit


# inside the training loop, after sampling S, A, R, S2, D from the buffer:
with torch.no_grad():
    noise = (torch.randn_like(A) * policy_noise * act_limit).clamp(-noise_clip * act_limit, noise_clip * act_limit)
    a2 = (actor_target(S2) + noise).clamp(-act_limit, act_limit)   # target policy smoothing
    q1_t, q2_t = critic_target(S2, a2)
    y = R + gamma * (1 - D) * torch.min(q1_t, q2_t)                 # clipped double Q
q1, q2 = critic(S, A)
critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
opt_critic.zero_grad(); critic_loss.backward(); opt_critic.step()
if t % policy_delay == 0:                                           # delayed policy update
    actor_loss = -critic(S, actor(S))[0].mean()
    opt_actor.zero_grad(); actor_loss.backward(); opt_actor.step()
    soft_update(actor_target, actor, tau); soft_update(critic_target, critic, tau)
```

**The lines that matter.**

- `TwinQ` takes the **action as an input** and returns a single number per critic. This is the structural difference from DQN's network, which took only the state and returned one value per discrete action. It is what lets the critic be queried at any continuous action, and what forces an actor to exist, since the max over actions can no longer be read off the output.
- `torch.tanh(self.net(s)) * self.act_limit` bounds the actor's output to the valid action range. Without it the actor drifts outside the range, the environment clips the action, and the critic is trained on actions that were never executed.
- `torch.min(q1_t, q2_t)` is the clipped double Q. One line, and it is the main reason TD3 is stable where DDPG is not.
- `actor_target(S2) + noise` with the `clamp` is target policy smoothing. Note that the noise is applied to the **target** action used for the critic's regression target, not to the exploration action.
- `-critic(S, actor(S))[0].mean()` is the actor loss: minimise the negative of the first critic's estimate at the actor's own action. Gradients flow from $$Q$$ through $$a$$ into $$\theta$$. The actor never sees a reward directly; it learns only what the critic tells it.
- `if t % policy_delay == 0` gives the critics two updates for every actor update.

## 3. SAC: maximum entropy

Soft Actor-Critic (Haarnoja et al. 2018) keeps the twin critics and adds a different idea. Instead of maximising return alone, maximise return **plus the entropy of the policy** at every step:

$$
J(\pi) = \sum_t \mathbb{E}\big[ r_t + \alpha \, \mathcal{H}[\pi(\cdot \mid s_t)] \big], \qquad \mathcal{H}[\pi(\cdot \mid s)] = -\mathbb{E}_{a \sim \pi}[\log \pi(a \mid s)]
$$

The temperature $$\alpha$$ trades the two off. Three things follow.

- **Exploration is built in.** The policy is rewarded for staying random, so it keeps trying alternatives without any external noise schedule.
- **Robustness.** A policy that is good in many ways, rather than at one sharp optimum, is more tolerant of perturbations and transfers better.
- **The critic learns a soft value.** The Bellman target includes the entropy of the next step:

$$
y = r + \gamma \Big( \min_{i} Q_{\phi_i^-}(s', a') - \alpha \log \pi_\theta(a' \mid s') \Big), \qquad a' \sim \pi_\theta(\cdot \mid s')
$$

The actor is a **stochastic** policy, a Gaussian whose mean and standard deviation are network outputs, squashed through a tanh to respect the action bounds. It is trained to maximise the soft value, by the **reparameterisation trick**: sample $$a = \tanh(\mu_\theta(s) + \sigma_\theta(s) \cdot \xi)$$ with $$\xi \sim \mathcal{N}(0, 1)$$, so that gradients can flow from the critic through the sample into $$\theta$$:

$$
J_\pi(\theta) = \mathbb{E}_{s, \xi}\Big[ \alpha \log \pi_\theta(a \mid s) - \min_i Q_{\phi_i}(s, a) \Big]
$$

**Automatic temperature.** The original SAC needed $$\alpha$$ tuned per task. The follow-up (Haarnoja et al. 2019) learns it: pick a **target entropy** $$\bar{\mathcal{H}}$$ (the heuristic is $$-\dim(\mathcal{A})$$), and adjust $$\alpha$$ to hold the policy's entropy near it:

$$
J(\alpha) = \mathbb{E}_{a \sim \pi}\big[ -\alpha \log \pi(a \mid s) - \alpha \bar{\mathcal{H}} \big]
$$

When the policy is more random than the target, $$\alpha$$ falls and return takes over; when it is less random, $$\alpha$$ rises and entropy is rewarded more. This removed the only hyperparameter that mattered, and it is why SAC is known as the algorithm that works out of the box.

### 3.1 The algorithm step by step

- *Initialise*: stochastic actor $$\pi_\theta$$, twin critics and their targets, $$\log \alpha$$, empty buffer; random actions for the first few thousand steps.
- *Each environment step*: sample $$a \sim \pi_\theta(\cdot \mid s)$$, store the transition. No external noise.
- *Each gradient step*:
  1. Sample a minibatch.
  2. **Critic target**: sample $$a' \sim \pi_\theta(\cdot \mid s')$$ with its $$\log \pi_\theta(a' \mid s')$$; $$y = r + \gamma (1 - \text{done}) \big( \min_i Q_{\phi_i^-}(s', a') - \alpha \log \pi_\theta(a' \mid s') \big)$$.
  3. **Critic step** on $$\sum_i (Q_{\phi_i}(s, a) - y)^2$$.
  4. **Actor step**: sample $$\tilde{a} \sim \pi_\theta(\cdot \mid s)$$ by reparameterisation, minimise $$\alpha \log \pi_\theta(\tilde{a} \mid s) - \min_i Q_{\phi_i}(s, \tilde{a})$$.
  5. **Temperature step**: minimise $$-\log\alpha \cdot (\log \pi_\theta(\tilde{a} \mid s) + \bar{\mathcal{H}})$$, using the log probabilities from step 4 as constants.
  6. Soft-update the critic targets. There is no actor target network in SAC.

### 3.2 The code

```python
class GaussianActor(nn.Module):
    """SAC actor: a squashed Gaussian. Outputs mean and log std, samples with tanh."""

    def __init__(self, obs_dim, act_dim, act_limit):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim)
        self.act_limit = act_limit

    def forward(self, s, deterministic=False):
        mu, log_std = self.net(s).chunk(2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        u = mu if deterministic else mu + std * torch.randn_like(mu)   # reparameterised sample
        a = torch.tanh(u)
        # log prob of the squashed action: Gaussian log density minus the tanh Jacobian
        logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        logp -= (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return a * self.act_limit, logp


# inside the training loop:
alpha = log_alpha.exp().detach()
with torch.no_grad():                                                # critic target
    a2, logp2 = actor(S2)
    q1_t, q2_t = critic_target(S2, a2)
    y = R + gamma * (1 - D) * (torch.min(q1_t, q2_t) - alpha * logp2)
q1, q2 = critic(S, A)
critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
opt_critic.zero_grad(); critic_loss.backward(); opt_critic.step()

a_new, logp = actor(S)                                               # actor
q1_pi, q2_pi = critic(S, a_new)
actor_loss = (alpha * logp - torch.min(q1_pi, q2_pi)).mean()
opt_actor.zero_grad(); actor_loss.backward(); opt_actor.step()

alpha_loss = -(log_alpha * (logp.detach() + target_entropy)).mean()  # temperature
opt_alpha.zero_grad(); alpha_loss.backward(); opt_alpha.step()
soft_update(critic_target, critic, tau)
```

**The lines that matter.**

- `mu + std * torch.randn_like(mu)` is the reparameterisation trick. The randomness is in `randn_like`, which has no parameters; `mu` and `std` are differentiable network outputs. That is what allows `actor_loss.backward()` to push gradients from the critic through the sampled action into the actor. A `torch.distributions.Normal(...).sample()` would cut the graph; `.rsample()` is the equivalent.
- `logp -= (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)` is the change-of-variables correction for the tanh. The density of $$a = \tanh(u)$$ is the Gaussian density of $$u$$ divided by $$|da/du| = 1 - \tanh^2(u)$$. The expression is a numerically stable form of $$-\log(1 - \tanh^2 u)$$. Get it wrong and the entropy term is wrong everywhere.
- `log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)` with bounds $$(-5, 2)$$ stops the policy from collapsing to a point mass or exploding to uniform in the first unstable updates.
- `torch.min(q1_t, q2_t) - alpha * logp2` is the soft target: the twin minimum, as in TD3, minus the (scaled) log probability of the next action, which is the entropy bonus for that step.
- `alpha * logp - torch.min(q1_pi, q2_pi)` is the actor loss: pay $$\alpha$$ for every nat of certainty, earn the critic's value. The actor uses the **online** critics, not the targets.
- `alpha_loss = -(log_alpha * (logp.detach() + target_entropy))`: with `logp` detached, this has gradient $$-(\log\pi + \bar{\mathcal{H}})$$ with respect to $$\log\alpha$$. If the policy is more random than the target, $$\log \pi$$ is very negative, the bracket is negative, the gradient is positive, and descent **lowers** $$\alpha$$. Parameterising $$\log\alpha$$ rather than $$\alpha$$ keeps the temperature positive without a constraint.
- There is **no exploration noise** anywhere and **no actor target network**. The stochastic policy does the first job and the entropy term makes the second unnecessary.

## 4. Worked updates

**TD3 target.** Pendulum, actions in $$[-2, 2]$$, $$\gamma = 0.99$$. A transition with $$r = -1.2$$, not terminal. The target actor says $$\mu_{\theta^-}(s') = 1.3$$; the smoothing noise draw is $$0.35$$, within the clip of $$\pm 0.5$$, so $$a' = 1.65$$. The two target critics at $$(s', 1.65)$$ say $$-90.0$$ and $$-96.0$$.

| Quantity | Value |
|---|---|
| $$\min_i Q_{\phi_i^-}(s', a')$$ | $$-96.0$$ |
| Target $$y = -1.2 + 0.99 \times (-96.0)$$ | $$-96.24$$ |
| DDPG target with the single critic $$Q_1$$ | $$-1.2 + 0.99 \times (-90.0) = -90.30$$ |

Six points of difference on one transition. If $$Q_1$$ is the one that is wrong (too optimistic, which is the typical failure), DDPG would propagate the error and TD3 would not.

**SAC target.** Same transition, now the stochastic actor samples $$a'$$ with $$\log \pi_\theta(a' \mid s') = -0.8$$, the target critics say $$-95.0$$ and $$-92.0$$, and $$\alpha = 0.2$$.

| Quantity | Value |
|---|---|
| $$\min_i Q_{\phi_i^-}(s', a')$$ | $$-95.0$$ |
| Entropy bonus $$-\alpha \log \pi = -0.2 \times (-0.8)$$ | $$+0.16$$ |
| Target $$y = -1.2 + 0.99 \times (-95.0 + 0.16)$$ | $$-95.09$$ |
| Without the entropy term | $$-95.25$$ |
| With the mean of the two critics instead of the min | $$-93.61$$ |

The entropy term is small per step (0.16 against values near 100) but it accumulates through bootstrapping into a preference for states where the policy can afford to stay random. The min-versus-mean choice is worth 1.5 points here, larger than the entropy effect, which is why both algorithms share it.

**The tanh correction.** The actor outputs $$\mu = 1.2$$, $$\sigma = 0.5$$ and the pre-squash sample is $$u = 1.5$$, giving $$a = 2 \tanh(1.5) = 1.81$$. The Gaussian log density of $$u$$ is $$-0.406$$. The Jacobian term $$\log(1 - \tanh^2 u)$$ equals $$-1.711$$, so the log density of $$a$$ is $$-0.406 + 1.711 = 1.305$$. Positive, which is fine for a density: squashing compresses the tail of the Gaussian into a narrow band near the action limit, so the probability density there is high. Skipping the correction would report $$-0.406$$, understating $$\log\pi$$ by 1.7 nats precisely on the actions near the bounds, and the entropy bonus would be wrong by $$1.7 \alpha$$ exactly where the policy is most decisive.

**The temperature update.** Target entropy $$\bar{\mathcal{H}} = -1$$ for a one-dimensional action. If the minibatch mean of $$\log \pi$$ is $$-0.4$$ (entropy 0.4, above the target), the gradient with respect to $$\log\alpha$$ is $$-(-0.4 - 1) = +1.4$$ and gradient descent **lowers** $$\alpha$$: the policy is random enough, stop paying for entropy. If the mean $$\log\pi$$ is $$+2.0$$ (entropy $$-2$$, below the target), the gradient is $$-(2 - 1) = -1$$ and $$\alpha$$ **rises**. In our run $$\alpha$$ fell from 0.154 to 0.033 over 20,000 steps as the policy sharpened on a solved task.

## 5. Results

Pendulum-v1: swing a pendulum up and hold it, torque in $$[-2, 2]$$, reward is minus the squared angle, velocity and torque, episodes of 200 steps. A random policy scores about $$-1,200$$ to $$-1,500$$; a good policy about $$-100$$ to $$-150$$ depending on the start. Both agents used 256-unit networks, Adam at $$3 \times 10^{-4}$$, batch 256, $$\tau = 0.005$$, 1,000 random warm-up steps, one gradient step per environment step. Evaluation is deterministic, 5 episodes.

| Env steps | SAC return | SAC $$\alpha$$ | TD3 return |
|---|---|---|---|
| 2,000 | -1,543.8 | 0.154 | -1,508.5 |
| 4,000 | -285.8 | 0.143 | -1,221.8 |
| 6,000 | -284.2 | 0.158 | -158.7 |
| 8,000 | -97.4 | 0.118 | -126.1 |
| 10,000 | -96.6 | 0.116 | -124.4 |
| 12,000 | -96.5 | 0.099 | -99.9 |
| 16,000 | -96.5 | 0.062 | -97.0 |
| 20,000 | -99.0 | 0.033 | -96.8 |

Both solve the task, SAC by 8,000 steps and TD3 by 12,000, with the same final performance. For comparison, PPO in part 4 needed about 150,000 CartPole steps for an easier task. That ratio, roughly an order of magnitude in environment steps, is the whole case for off-policy methods when steps are expensive. The cost is wall-clock: 20,000 steps here means 20,000 gradient steps on three or four networks, several minutes of CPU, where PPO's 150,000 steps took under a minute. **Sample efficiency and compute efficiency are different things**, and which one you need depends on whether your environment is a simulator or the real world.

## 6. SAC vs TD3

| | TD3 | SAC |
|---|---|---|
| Policy | Deterministic | Stochastic, squashed Gaussian |
| Exploration | Gaussian noise added outside the policy | Entropy term in the objective, no external noise |
| Overestimation control | Twin min, target smoothing, delayed updates | Twin min, entropy regularisation |
| Hyperparameters that matter | Exploration noise, smoothing noise | Almost none with automatic temperature |
| Target networks | Actor and critics | Critics only |
| Final performance | Equivalent on most benchmarks | Equivalent on most benchmarks |
| When it has the edge | Tasks where a sharp deterministic policy is needed and noise scales are known | New tasks with no tuning budget, tasks that benefit from multimodal behaviour |

The honest summary from the benchmark literature: they tie. SAC is the default because of the temperature trick, TD3 is the choice when you want a deterministic controller and are willing to set two noise scales.

## 7. Strengths and limits of both

| Pros | Cons |
|---|---|
| Off-policy: replay buffer, each transition reused many times | More compute per environment step than on-policy methods |
| An order of magnitude more sample-efficient than PPO | Harder to parallelise across thousands of environments |
| Continuous actions, any dimension | Continuous actions only; for discrete actions use DQN or a discrete SAC variant |
| SAC needs almost no tuning | Replay buffers struggle when the environment drifts over time |
| The standard for real-robot learning | Four to five networks to keep in sync, more implementation surface |

## 8. Who uses them in production

| Organisation | Application | Method |
|---|---|---|
| Sony AI | Gran Turismo Sophy, shipped in GT7 as an opponent for players | QR-SAC, SAC with a distributional critic, trained on a thousand PlayStations |
| Google Brain and Berkeley robotics | Quadruped locomotion learned on a real robot in about two hours | SAC with automatic temperature; the paper that introduced it (Haarnoja et al. 2019) |
| Robotics companies and labs | Real-world manipulation, grasping, in-hand tasks with few samples | SAC and TD3 are the standard off-policy continuous-control baselines, often as the fine-tuning stage after simulation |
| Alibaba | Learning to rank in Taobao search | DDPG-lineage deterministic policy gradient over continuous ranking weights |
| Wayve | Early real-car lane following learned in a day | DDPG, the direct ancestor of TD3 |
| Microsoft Project Bonsai (retired 2024) | Industrial process control for customers such as PepsiCo | SAC and PPO behind a machine-teaching interface |
| Building and energy control research, HVAC | Setpoint control in simulated and pilot buildings | SAC is the most common choice in published pilots |
| Finance research | Continuous portfolio allocation and hedging | SAC and TD3 in most recent papers, with heavy risk constraints |

The production footprint is smaller than PPO's. Where a simulator exists, teams run PPO at scale because wall-clock is cheap. Where it does not, and the data comes from a physical system one step at a time, SAC and TD3 are the methods that make learning possible at all. The next post, on [offline RL]({% post_url 2026-12-31-deep-rl-part-6-offline-rl %}), takes that one step further: what if you cannot interact at all and only have a log.

## References

- Lillicrap et al., *Continuous control with deep reinforcement learning* (2016). DDPG.
- Fujimoto, van Hoof and Meger, *Addressing function approximation error in actor-critic methods* (2018). TD3.
- Haarnoja, Zhou, Abbeel and Levine, *Soft actor-critic: off-policy maximum entropy deep reinforcement learning with a stochastic actor* (2018).
- Haarnoja et al., *Soft actor-critic algorithms and applications* (2019). Automatic temperature and the real-robot results.
- Wurman et al., *Outracing champion Gran Turismo drivers with deep reinforcement learning* (Nature, 2022).
- OpenAI Spinning Up, the TD3 and SAC pages. The clearest reference implementations.
