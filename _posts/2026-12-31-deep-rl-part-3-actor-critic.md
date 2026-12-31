---
title: "Deep RL, part 3: actor-critic, learning a policy and a value function together"
date: 2026-12-31 18:46:00 +0100
categories: [Machine Learning, Reinforcement Learning]
tags: [reinforcement-learning, actor-critic, a2c, policy-gradient, pytorch]
description: "Actor-critic methods from the policy gradient theorem to a working A2C agent: why a critic cuts the variance, the n-step update, the code line by line, a hand-computed advantage and gradient, two implementation traps we hit, and the companies running actor-critic systems."
math: true
---

Third post of the [deep RL series]({% post_url 2026-12-31-deep-rl-part-1-q-learning %}). Parts 1 and 2 learned **values** and derived the policy by taking a max. This part learns the **policy directly**, keeps a value function alongside to make the learning signal usable, and ends with the algorithm (A2C) that PPO in [part 4]({% post_url 2026-12-31-deep-rl-part-4-ppo %}) refines.

## 1. Why learn the policy directly

Value-based methods have two structural limits. They need a $$\max$$ over actions, which rules out continuous actions. And the policy they produce is deterministic, which is wrong whenever the best behaviour is random: in partially observed problems, in games against an opponent, in any setting where predictability is itself a cost.

**Policy gradient** methods parameterise the policy itself, $$\pi_\theta(a \mid s)$$, as a network that outputs a probability distribution over actions, and move $$\theta$$ in the direction that increases the expected return $$J(\theta)$$. The **policy gradient theorem** says that direction is

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\left[ \nabla_\theta \log \pi_\theta(a_t \mid s_t) \; \Psi_t \right]
$$

where $$\Psi_t$$ is any quantity that measures how good the action $$a_t$$ turned out to be. The intuition: $$\nabla_\theta \log \pi_\theta(a_t \mid s_t)$$ is the direction that makes $$a_t$$ more likely in state $$s_t$$; multiplying by $$\Psi_t$$ pushes in that direction when the action was good and in the opposite direction when it was bad. Average over experience and you have a gradient ascent step on return.

The simplest choice is $$\Psi_t = G_t$$, the observed return: this is **REINFORCE**. It works and it is unbiased. It is also unusable in practice, because $$G_t$$ is a sum of hundreds of random rewards and its variance is enormous; a good action in a bad episode is punished, a bad action in a lucky episode is rewarded, and it takes millions of samples to average the noise out.

## 2. Actor-critic

### 2.1 The idea

Reduce the variance by **comparing** the action to a baseline: what we expected from that state anyway. Replace the return with the **advantage**

$$
A(s_t, a_t) = Q(s_t, a_t) - V(s_t)
$$

which is positive if the action did better than the state's average and negative otherwise. Subtracting a baseline that depends only on the state does not change the expected gradient, but it removes the part of the variance that comes from "this state is good or bad regardless of what I do".

We do not know $$V$$, so we learn it with a second network, the **critic** $$V_\phi(s)$$, trained by regression toward observed returns exactly as in Q-learning. The **actor** $$\pi_\theta$$ is trained with the policy gradient using the critic's advantage estimate. Each makes the other's job easier: a better critic gives the actor a cleaner signal, a better actor visits states where the critic's targets are more consistent.

### 2.2 The n-step estimate

How do we estimate $$Q(s_t, a_t)$$ for the advantage without a Q network? With the same bootstrapping trick as TD learning: take $$n$$ real rewards and then let the critic estimate the rest.

$$
\hat{Q}_t = r_t + \gamma r_{t+1} + \dots + \gamma^{n-1} r_{t+n-1} + \gamma^n V_\phi(s_{t+n}), \qquad \hat{A}_t = \hat{Q}_t - V_\phi(s_t)
$$

$$n = 1$$ gives the TD error, low variance but biased by the critic's mistakes; $$n = \infty$$ gives the Monte Carlo return, unbiased but noisy. A2C uses a small $$n$$ such as 5. The same $$\hat{Q}_t$$ serves as the regression target for the critic.

### 2.3 A2C: parallel environments

A3C (Mnih et al. 2016) ran many actors asynchronously on separate CPU threads. A2C is the synchronous version: $$N$$ copies of the environment run in lockstep, each produces $$n$$ steps, and the $$N \times n$$ transitions form one batch. The parallel environments decorrelate the data, which is the job the replay buffer did in DQN, and they do it **on-policy**, so no stale data is involved.

### 2.4 The loss

Three terms, one gradient step:

$$
\mathcal{L} = \underbrace{-\frac{1}{Nn}\sum_t \log \pi_\theta(a_t \mid s_t) \, \hat{A}_t}_{\text{actor}}
\;+\; c_v \underbrace{\frac{1}{Nn}\sum_t \left( \hat{Q}_t - V_\phi(s_t) \right)^2}_{\text{critic}}
\;-\; c_e \underbrace{\frac{1}{Nn}\sum_t \mathcal{H}\!\left[\pi_\theta(\cdot \mid s_t)\right]}_{\text{entropy bonus}}
$$

The entropy term rewards the policy for staying random. Without it the policy tends to collapse onto one action early, before it has seen enough to know whether that action is good. $$c_e$$ is small, typically 0.01.

### 2.5 The algorithm step by step

Inputs: $$N$$ environments, rollout length $$n$$, discount $$\gamma$$, coefficients $$c_v$$, $$c_e$$, learning rate.

- *Initialise*: actor $$\pi_\theta$$ and critic $$V_\phi$$; reset all $$N$$ environments.
- *Each update*:
  1. **Roll out** $$n$$ steps in all $$N$$ environments with the current policy, sampling $$a_t \sim \pi_\theta(\cdot \mid s_t)$$. Record $$\log \pi_\theta(a_t \mid s_t)$$, $$V_\phi(s_t)$$, $$r_t$$, done flags and the policy entropy at each step.
  2. **Bootstrap**: compute $$V_\phi(s_{t+n})$$ for the state each environment ended in.
  3. **Returns**, backwards from the last step: $$\hat{Q}_t = r_t + \gamma (1 - \text{done}_t) \hat{Q}_{t+1}$$, starting from $$\hat{Q}_{n} = V_\phi(s_{t+n})$$.
  4. **Advantages**: $$\hat{A}_t = \hat{Q}_t - V_\phi(s_t)$$.
  5. **One gradient step** on the three-term loss. The advantage in the actor term is treated as a constant.
  6. Discard the batch. The next rollout uses the updated policy.

Step 6 is the price of being on-policy: each transition is used for exactly one gradient step. DQN would have stored it and reused it a hundred times.

### 2.6 The code

```python
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn


class ActorCritic(nn.Module):
    """Separate actor and critic networks: the value loss cannot starve the policy gradient."""

    def __init__(self, obs_dim, n_actions):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                                   nn.Linear(64, n_actions))          # outputs logits
        self.critic = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                                    nn.Linear(64, 1))                 # outputs V(s)
        for net, last_gain in ((self.actor, 0.01), (self.critic, 1.0)):
            layers = [m for m in net if isinstance(m, nn.Linear)]
            for m in layers[:-1]:
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2)); nn.init.zeros_(m.bias)
            nn.init.orthogonal_(layers[-1].weight, gain=last_gain); nn.init.zeros_(layers[-1].bias)

    def forward(self, x):
        return self.actor(x), self.critic(x).squeeze(-1)


def train(n_envs=8, n_steps=5, total_updates=6000, gamma=0.99, lr=7e-4,
          value_coef=0.5, entropy_coef=0.01, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    envs = gym.vector.SyncVectorEnv([lambda: gym.make("CartPole-v1") for _ in range(n_envs)],
                                    autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    model = ActorCritic(4, 2)
    opt = torch.optim.RMSprop(model.parameters(), lr=lr, alpha=0.99, eps=1e-5)
    obs, _ = envs.reset(seed=seed)
    obs = torch.as_tensor(obs, dtype=torch.float32)
    ep_returns, running = [], np.zeros(n_envs)

    for update in range(total_updates):
        log_probs, values, rewards, dones, entropies = [], [], [], [], []
        for _ in range(n_steps):
            logits, v = model(obs)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            next_obs, r, term, trunc, _ = envs.step(a.numpy())
            running += r
            for i in np.where(term | trunc)[0]:
                ep_returns.append(running[i]); running[i] = 0
            log_probs.append(dist.log_prob(a)); values.append(v)
            rewards.append(torch.as_tensor(r, dtype=torch.float32))
            dones.append(torch.as_tensor(term | trunc, dtype=torch.float32))
            entropies.append(dist.entropy())
            obs = torch.as_tensor(next_obs, dtype=torch.float32)

        with torch.no_grad():
            _, bootstrap = model(obs)                 # V(s_{t+n}) to close the n-step return
        returns = torch.zeros(n_steps, n_envs)
        R = bootstrap
        for t in reversed(range(n_steps)):
            R = rewards[t] + gamma * (1 - dones[t]) * R
            returns[t] = R
        values = torch.stack(values); log_probs = torch.stack(log_probs)
        advantages = returns - values

        policy_loss = -(log_probs * advantages.detach()).mean()
        value_loss = advantages.pow(2).mean()
        entropy = torch.stack(entropies).mean()
        loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()

        if (update + 1) % 250 == 0 and ep_returns:
            print(f"update {update+1:5d}  env steps {(update+1)*n_steps*n_envs:7d}  "
                  f"mean return (last 20 eps) {np.mean(ep_returns[-20:]):6.1f}  entropy {entropy.item():.3f}")
    return ep_returns
```

**The lines that matter.**

- `self.actor` and `self.critic` are **two separate networks**. The first version of this code shared a body between them and learned four times slower (section 2.9). The critic's regression loss on CartPole involves targets around 100 and its gradient dominates a shared trunk.
- `nn.init.orthogonal_(layers[-1].weight, gain=0.01)` on the actor's output layer starts the policy almost exactly uniform, so the first rollouts are genuine exploration and the first gradients are not dominated by an accidental initial preference. The critic's output layer gets gain 1.
- `torch.distributions.Categorical(logits=logits)` turns the actor's raw outputs into a distribution; `dist.sample()` draws the action, `dist.log_prob(a)` gives the $$\log \pi_\theta(a \mid s)$$ the gradient needs, `dist.entropy()` the bonus term. For continuous actions you would use `Normal(mean, std)` and nothing else changes.
- `autoreset_mode=gym.vector.AutoresetMode.SAME_STEP` is a Gymnasium 1.x detail that cost an afternoon. The default mode resets a finished environment on the **next** call, returning a dummy transition with reward 0 whose action is ignored. Those fake transitions were silently entering every batch and corrupting the returns.
- `R = rewards[t] + gamma * (1 - dones[t]) * R`, iterated backwards from `bootstrap`, is the n-step return. The `(1 - dones[t])` cuts the chain at episode boundaries, exactly like the terminal check in Q-learning.
- `advantages.detach()` in the policy loss is the single most important line. The advantage must be a **constant** with respect to the actor's parameters; otherwise the actor would learn to change the critic's outputs rather than to pick better actions. The same `advantages` tensor, **not** detached, is squared for the critic loss, which is how the critic learns.
- `-(log_probs * advantages.detach()).mean()` has a minus sign because optimisers minimise and we want to **maximise** $$\log \pi \cdot A$$. Positive advantage: the loss falls when the log probability rises, so the action gets more likely. Negative advantage: the opposite.
- `clip_grad_norm_(..., 0.5)` caps the total gradient norm. Policy gradients occasionally produce huge updates from one unusual batch, and a single large step can destroy a policy that is not stored anywhere else.

### 2.7 A worked update

**Returns and advantages.** One environment, $$n = 3$$, $$\gamma = 0.99$$, rewards $$(1, 1, 1)$$, no episode ends, the critic says $$V(s_0), V(s_1), V(s_2) = (18.0, 19.5, 21.0)$$ and $$V(s_3) = 20.0$$ for the bootstrap state.

| $$t$$ | Computation | $$\hat{Q}_t$$ | $$V(s_t)$$ | $$\hat{A}_t$$ |
|---|---|---|---|---|
| 2 | $$1 + 0.99 \times 20.0$$ | 20.800 | 21.0 | -0.200 |
| 1 | $$1 + 0.99 \times 20.800$$ | 21.592 | 19.5 | +2.092 |
| 0 | $$1 + 0.99 \times 21.592$$ | 22.376 | 18.0 | +4.376 |

The actions at $$t = 0$$ and $$t = 1$$ get positive advantages, since the trajectory turned out better than the critic predicted from those states, and will be made more likely. The action at $$t = 2$$ is slightly below expectation and will be made slightly less likely. The critic is simultaneously trained to move $$V(s_0)$$ from 18.0 toward 22.376, and so on.

If the episode had **ended** at $$t = 1$$, the chain is cut: $$\hat{Q}_1 = 1 + 0.99 \times 0 = 1.0$$ and $$\hat{Q}_0 = 1 + 0.99 \times 1.0 = 1.99$$, while $$\hat{Q}_2 = 20.8$$ belongs to the new episode. Compare $$\hat{Q}_0 = 1.99$$ with $$V(s_0) = 18.0$$: the advantage is $$-16$$ and the action that led to the fall is punished hard.

**The gradient direction.** Take one state where the actor's logits are $$(0.2, -0.3)$$, so $$\pi = (0.622, 0.378)$$, and action 0 was taken with advantage $$+2$$. The gradient of the policy loss with respect to the logits is $$(-0.755, +0.755)$$. Gradient **descent** subtracts it: logit 0 goes up, logit 1 goes down, action 0 becomes more probable. With advantage $$-1.5$$ instead, the gradient is $$(+0.566, -0.566)$$: same direction reversed, scaled by $$1.5 / 2$$. The magnitude of the advantage sets the size of the step and its sign sets the direction. That is the whole policy gradient in two numbers.

### 2.8 Results

8 environments, 5-step rollouts (40 transitions per update), RMSprop at $$7 \times 10^{-4}$$:

| Env steps | Mean return (last 20 episodes) | Policy entropy |
|---|---|---|
| 10,000 | 113.5 | 0.624 |
| 20,000 | 280.4 | 0.523 |
| 40,000 | 321.5 | 0.555 |
| 80,000 | 371.9 | 0.528 |
| 120,000 | 74.3 | 0.568 |
| 140,000 | 500.0 | 0.473 |
| 200,000 | 498.2 | 0.361 |
| 240,000 | 478.6 | 0.459 |

The maximum possible return is 500, reached at 140,000 steps. Note the dip to 74 at 120,000 steps right before it: on-policy methods have no buffer of past good behaviour to fall back on, so one bad batch can knock the policy off course, and the entropy bonus is what lets it recover rather than collapse. The entropy column drifts down from 0.69 (uniform over two actions) as the policy becomes more decisive, but never reaches zero.

### 2.9 Two traps we hit

**Shared network.** With a single trunk feeding both heads, the same run reached only 94 after 150,000 steps. The critic's targets (returns up to 100) produce gradients an order of magnitude larger than the actor's, and with the gradient norm clipped at 0.5, the actor's share of each update was negligible. Separate networks, or a much smaller value coefficient, or normalising the returns, all fix it. Stable-Baselines3 and CleanRL use separate networks for exactly this reason on small control tasks.

**Vector environment auto-reset.** Described above. It made the agent treat the first step of every new episode as a continuation of the previous one with a reward of zero. Learning still happened, slowly, which is the worst kind of bug: nothing crashes, the numbers are just worse than they should be.

## 3. The actor-critic family

A2C is the on-policy, discrete-action baseline. The family is much wider.

| Method | Setting | Key idea |
|---|---|---|
| A3C (2016) | On-policy, asynchronous | Many CPU actors with Hogwild-style updates; A2C is its synchronous version |
| IMPALA (2018) | Off-policy-ish, massively distributed | Actors send trajectories to a central learner; V-trace corrects for the policy lag |
| PPO (2017) | On-policy | A2C plus a clipped objective that permits several epochs per batch, see part 4 |
| DDPG (2016), TD3 (2018) | Off-policy, continuous actions | Deterministic actor, Q critic, replay buffer: DQN's machinery for continuous control |
| SAC (2018) | Off-policy, continuous actions | Stochastic actor with an entropy term in the **reward**, twin critics; the most sample-efficient model-free default |
| MPO (2018) | Off-policy | Policy update as a constrained inference problem; the controller behind DeepMind's tokamak work |

## 4. Strengths and limits

| Pros | Cons |
|---|---|
| Any action space, discrete or continuous | On-policy variants discard data after one use: sample-hungry |
| Stochastic policy with built-in exploration via entropy | One gradient step per batch; a large step can wreck the policy |
| Lower variance than REINFORCE, no max over actions | Two networks to tune, and their loss scales interact |
| Scales across many parallel environments | Sensitive to initialisation, normalisation and reward scale |

**Use A2C when** you want the simplest on-policy actor-critic to understand or to extend. **Use PPO (part 4)** when you want the same thing to actually work with fewer surprises. **Use SAC or TD3** when actions are continuous and environment steps are expensive.

## 5. Who uses actor-critic methods in production

| Organisation | Application | Method |
|---|---|---|
| Google DeepMind | AlphaStar, StarCraft II at grandmaster level | Actor-critic with V-trace off-policy correction (IMPALA lineage), population-based training |
| Google DeepMind and EPFL | Magnetic control of plasma in the TCV tokamak | MPO, an off-policy actor-critic, controlling a real fusion experiment (Nature 2022) |
| Google DeepMind | Multi-task agents on DMLab and Atari-57 | IMPALA, the distributed actor-critic architecture |
| Sony AI | Gran Turismo Sophy, racing against top human drivers, shipped in GT7 | QR-SAC, a distributional Soft Actor-Critic |
| Alibaba | Learning to rank in Taobao search | Deterministic policy gradient (DDPG lineage) over ranking weights, partly trained in a learned user simulator |
| Wayve | Early autonomous driving demos, lane following on a real car | DDPG, trained on the vehicle in under a day (2018) |
| Robotics labs and companies | Real-robot manipulation and locomotion with few samples | SAC and TD3 as the standard off-policy continuous-control choices |
| OpenAI, Anthropic, Tencent, Boston Dynamics and others | See part 4 | PPO is itself an actor-critic |

The actor-critic structure is the common skeleton of nearly every deep RL system in production. On-policy A2C itself is rarely the deployed variant; PPO took its place for simulators and language models, SAC for sample-limited continuous control. [Part 4]({% post_url 2026-12-31-deep-rl-part-4-ppo %}) explains what PPO adds.

## References

- Sutton, McAllester, Singh and Mansour, *Policy gradient methods for reinforcement learning with function approximation* (1999). The policy gradient theorem.
- Williams, *Simple statistical gradient-following algorithms for connectionist reinforcement learning* (1992). REINFORCE.
- Mnih et al., *Asynchronous methods for deep reinforcement learning* (2016). A3C.
- Espeholt et al., *IMPALA: scalable distributed deep-RL with importance weighted actor-learner architectures* (2018).
- Haarnoja et al., *Soft actor-critic* (2018). Fujimoto et al., *Addressing function approximation error in actor-critic methods* (2018). TD3.
- Degrave et al., *Magnetic control of tokamak plasmas through deep reinforcement learning* (Nature, 2022).
- Wurman et al., *Outracing champion Gran Turismo drivers with deep reinforcement learning* (Nature, 2022).
