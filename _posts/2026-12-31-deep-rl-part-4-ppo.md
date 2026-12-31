---
title: "Deep RL, part 4: PPO, the clipped policy gradient that became the default"
date: 2026-12-31 18:58:00 +0100
categories: [Machine Learning, Reinforcement Learning]
tags: [reinforcement-learning, ppo, policy-gradient, rlhf, pytorch]
description: "Proximal Policy Optimisation explained: the trust-region problem it solves, the clipped surrogate objective, generalised advantage estimation, the algorithm step by step, a PyTorch implementation explained line by line, hand-computed clipping and GAE examples, diagnostics, and the list of companies that run PPO, from OpenAI Five to ChatGPT and Boston Dynamics."
math: true
---

Last post of the [deep RL series]({% post_url 2026-12-31-deep-rl-part-1-q-learning %}). [Part 3]({% post_url 2026-12-31-deep-rl-part-3-actor-critic %}) built A2C and noted its central weakness: one gradient step per batch, then the data is thrown away, and a step that is too large can destroy the policy with no way back. PPO (Schulman et al. 2017) fixes both with one idea, and in doing so became the most widely deployed RL algorithm of the last decade.

## 1. The problem: how far can you trust a batch

A policy gradient step is only valid for the policy that collected the data. After the step, the policy is different, the data is slightly off-policy, and a second step on the same batch is already biased. Take too many steps, or one step that is too big, and the policy can move into a region where it performs terribly, from which it will collect terrible data, from which it cannot recover. In RL, unlike supervised learning, a bad update poisons the next dataset.

**Trust region policy optimisation** (TRPO, 2015) solved this properly: maximise the improvement subject to a constraint that the new policy stays within a KL divergence budget of the old one. It works, and it needs a second-order optimiser, a conjugate-gradient solve and a line search per update. PPO gets most of the benefit with a first-order trick.

## 2. PPO

### 2.1 The clipped objective

Write the **probability ratio** between the new policy being optimised and the old policy that collected the data:

$$
\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_\text{old}}(a_t \mid s_t)}
$$

It is 1 before any update. Plain policy gradient with importance weighting would maximise $$\rho_t \hat{A}_t$$. PPO maximises instead

$$
L^\text{CLIP}(\theta) = \mathbb{E}_t\left[ \min\!\left( \rho_t \hat{A}_t, \; \text{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon) \, \hat{A}_t \right) \right]
$$

with $$\epsilon$$ typically 0.1 or 0.2. Read the $$\min$$ case by case.

- **Positive advantage** (the action was good, we want $$\rho_t$$ to grow): once $$\rho_t > 1 + \epsilon$$ the clipped term is the smaller one, it is a constant, and its gradient is zero. The objective stops rewarding further increases of this action's probability.
- **Negative advantage** (the action was bad, we want $$\rho_t$$ to shrink): once $$\rho_t < 1 - \epsilon$$ the clipped term is the smaller one, again constant, again zero gradient. The objective stops pushing this action down.
- **In the other direction** (the ratio moved the wrong way), the unclipped term is the smaller one and the gradient is intact: the objective still pulls the policy back toward the data.

So the clip is **one-sided**: it removes the incentive to move further than $$\epsilon$$ in the direction the advantage points, and never blocks a correction. The result is a pessimistic lower bound on the true objective, and because the gradient dies outside the interval, the optimiser can take **several epochs of minibatch steps on the same batch** without running away. That is where the sample efficiency over A2C comes from.

### 2.2 Generalised advantage estimation

A2C used an $$n$$-step return for the advantage, which forces a single choice of $$n$$. GAE (Schulman et al. 2016) blends all horizons with a parameter $$\lambda$$. Define the one-step TD error

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

then

$$
\hat{A}_t = \delta_t + (\gamma\lambda)\,\delta_{t+1} + (\gamma\lambda)^2\,\delta_{t+2} + \dots
= \delta_t + \gamma\lambda(1 - \text{done}_t)\,\hat{A}_{t+1}
$$

$$\lambda = 0$$ gives the one-step TD advantage, lowest variance and most bias; $$\lambda = 1$$ gives the full Monte Carlo advantage. $$\lambda = 0.95$$ is the universal default. The returns used as critic targets are $$\hat{A}_t + V(s_t)$$.

### 2.3 The algorithm step by step

Inputs: $$N$$ environments, rollout length $$T$$, epochs $$K$$, minibatch size $$M$$, clip $$\epsilon$$, $$\gamma$$, $$\lambda$$.

- *Initialise*: actor $$\pi_\theta$$ and critic $$V_\phi$$.
- *Each update*:
  1. **Roll out** $$T$$ steps in all $$N$$ environments with the current policy. Store $$s_t$$, $$a_t$$, $$\log \pi_{\theta_\text{old}}(a_t \mid s_t)$$, $$r_t$$, done flags and $$V_\phi(s_t)$$.
  2. **Bootstrap** with $$V_\phi(s_{T})$$ and compute **GAE advantages** backwards, then returns $$\hat{R}_t = \hat{A}_t + V_\phi(s_t)$$.
  3. **For $$K$$ epochs**: shuffle the $$N T$$ transitions into minibatches of size $$M$$; for each minibatch:
     - recompute $$\log \pi_\theta(a_t \mid s_t)$$ with the **current** parameters, form the ratio $$\rho_t$$ against the stored old log probability;
     - normalise the minibatch advantages to zero mean and unit variance;
     - loss $$= -L^\text{CLIP} + c_v (V_\phi(s_t) - \hat{R}_t)^2 - c_e \mathcal{H}[\pi_\theta]$$;
     - one gradient step, clipped to a maximum norm.
  4. Discard the batch.

The structure is A2C with step 3 expanded from one step into $$K$$ epochs of minibatches, made safe by the ratio and the clip.

### 2.4 The code

The `ActorCritic` network is the one from part 3: separate actor and critic, orthogonal initialisation.

```python
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from a2c import ActorCritic


def train(n_envs=8, n_steps=128, total_updates=150, epochs=4, minibatch=256,
          gamma=0.99, lam=0.95, clip=0.2, lr=2.5e-4, value_coef=0.5, entropy_coef=0.01, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    envs = gym.vector.SyncVectorEnv([lambda: gym.make("CartPole-v1") for _ in range(n_envs)],
                                    autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    model = ActorCritic(4, 2)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    obs, _ = envs.reset(seed=seed)
    obs = torch.as_tensor(obs, dtype=torch.float32)
    ep_returns, running = [], np.zeros(n_envs)

    for update in range(total_updates):
        # ---- 1. collect a rollout with the current policy ----
        B_obs = torch.zeros(n_steps, n_envs, 4); B_act = torch.zeros(n_steps, n_envs, dtype=torch.long)
        B_logp = torch.zeros(n_steps, n_envs); B_rew = torch.zeros(n_steps, n_envs)
        B_done = torch.zeros(n_steps, n_envs); B_val = torch.zeros(n_steps, n_envs)
        for t in range(n_steps):
            with torch.no_grad():
                logits, v = model(obs)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
            next_obs, r, term, trunc, _ = envs.step(a.numpy())
            running += r
            for i in np.where(term | trunc)[0]:
                ep_returns.append(running[i]); running[i] = 0
            B_obs[t], B_act[t], B_logp[t], B_val[t] = obs, a, dist.log_prob(a), v
            B_rew[t] = torch.as_tensor(r); B_done[t] = torch.as_tensor(term | trunc, dtype=torch.float32)
            obs = torch.as_tensor(next_obs, dtype=torch.float32)

        # ---- 2. generalised advantage estimation ----
        with torch.no_grad():
            _, next_v = model(obs)
        adv = torch.zeros(n_steps, n_envs); last = torch.zeros(n_envs)
        for t in reversed(range(n_steps)):
            nv = next_v if t == n_steps - 1 else B_val[t + 1]
            delta = B_rew[t] + gamma * (1 - B_done[t]) * nv - B_val[t]
            last = delta + gamma * lam * (1 - B_done[t]) * last
            adv[t] = last
        ret = adv + B_val

        # ---- 3. several epochs of clipped updates on the same data ----
        flat = lambda x: x.reshape(n_steps * n_envs, *x.shape[2:])
        f_obs, f_act, f_logp, f_adv, f_ret = map(flat, (B_obs, B_act, B_logp, adv, ret))
        n = n_steps * n_envs
        for _ in range(epochs):
            perm = torch.randperm(n)
            for start in range(0, n, minibatch):
                idx = perm[start:start + minibatch]
                logits, v = model(f_obs[idx])
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(f_act[idx])
                ratio = (new_logp - f_logp[idx]).exp()
                a_mb = f_adv[idx]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                pg_loss = -torch.min(ratio * a_mb, ratio.clamp(1 - clip, 1 + clip) * a_mb).mean()
                v_loss = (v - f_ret[idx]).pow(2).mean()
                entropy = dist.entropy().mean()
                loss = pg_loss + value_coef * v_loss - entropy_coef * entropy
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
        with torch.no_grad():
            clip_frac = ((ratio - 1).abs() > clip).float().mean().item()
        if (update + 1) % 10 == 0 and ep_returns:
            print(f"update {update+1:3d}  env steps {(update+1)*n_steps*n_envs:6d}  "
                  f"mean return (last 20 eps) {np.mean(ep_returns[-20:]):6.1f}  clip frac {clip_frac:.2f}")
    return ep_returns
```

**The lines that matter.**

- The rollout runs under `torch.no_grad()` and stores `dist.log_prob(a)` into `B_logp`. These are the **old** log probabilities, frozen. Everything in phase 3 is measured against them.
- `delta = B_rew[t] + gamma * (1 - B_done[t]) * nv - B_val[t]` is the TD error $$\delta_t$$ and `last = delta + gamma * lam * (1 - B_done[t]) * last` is the GAE recursion, run backwards. With `lam=1` this reduces to the A2C n-step advantage; with `lam=0` to the one-step TD error.
- `ret = adv + B_val` recovers the critic's regression target from the advantage. It is cheaper than computing returns separately and guarantees the two are consistent.
- `ratio = (new_logp - f_logp[idx]).exp()` is $$\rho_t$$, computed in log space for numerical safety. `new_logp` comes from a **fresh forward pass** with the current parameters; it changes with every minibatch step, while `f_logp` does not.
- `(a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)` normalises the advantages per minibatch. The clip is defined on the ratio, not the advantage, so this does not interact with the clipping; it just makes the gradient scale independent of the reward scale, which is why PPO works on CartPole (returns of 500) and on Atari (returns of 10) with the same learning rate.
- `torch.min(ratio * a_mb, ratio.clamp(1 - clip, 1 + clip) * a_mb)` is $$L^\text{CLIP}$$, with the minus sign because we minimise. `clamp` is the clip; `min` is the pessimistic choice between the two terms.
- The `for _ in range(epochs)` loop over shuffled minibatches is the part A2C could not afford. Four epochs of four minibatches means sixteen gradient steps per rollout instead of one.
- `clip_frac` measures how many samples in the last minibatch had their ratio clipped. It is the standard PPO health signal: around 0.1 to 0.3 means the policy is moving about as far as the clip allows; near 0 means the updates are conservative; above 0.5 means the learning rate is too high and the clip is doing all the work.

### 2.5 A worked clipping example

$$\epsilon = 0.2$$, the old policy gave the taken action probability $$0.4$$. Five cases for the new probability after some gradient steps:

| New $$\pi_\theta(a \mid s)$$ | Advantage | Ratio $$\rho$$ | Unclipped $$\rho A$$ | Clipped | Objective (min) | Gradient |
|---|---|---|---|---|---|---|
| 0.5 | +1 | 1.25 | +1.25 | +1.20 | +1.20 | **zero**, too far in the good direction |
| 0.6 | +1 | 1.50 | +1.50 | +1.20 | +1.20 | **zero** |
| 0.3 | +1 | 0.75 | +0.75 | +0.80 | +0.75 | flows, pulls the probability back up |
| 0.5 | -1 | 1.25 | -1.25 | -1.20 | -1.25 | flows, pushes the probability back down |
| 0.3 | -1 | 0.75 | -0.75 | -0.80 | -0.80 | **zero**, too far in the good direction |

Rows 1 and 2: the action was good, the policy already made it 25 or 50 percent more likely than before, and PPO refuses to reward going further. Row 5: the action was bad, the policy already cut it by 25 percent, and PPO stops pushing. Rows 3 and 4: the policy moved the wrong way during the epoch, and the full gradient is there to correct it. The clip never prevents a correction, only an overshoot.

### 2.6 A worked GAE example

Same trajectory as the A2C example in part 3: rewards $$(1, 1, 1)$$, $$V(s_0), V(s_1), V(s_2) = (18.0, 19.5, 21.0)$$, bootstrap $$V(s_3) = 20.0$$, $$\gamma = 0.99$$, $$\lambda = 0.95$$.

| $$t$$ | $$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$ | $$\hat{A}_t = \delta_t + \gamma\lambda \hat{A}_{t+1}$$ | Return $$\hat{A}_t + V(s_t)$$ |
|---|---|---|---|
| 2 | $$1 + 0.99 \times 20.0 - 21.0 = -0.200$$ | $$-0.200$$ | 20.800 |
| 1 | $$1 + 0.99 \times 21.0 - 19.5 = 2.290$$ | $$2.290 + 0.9405 \times (-0.200) = 2.102$$ | 21.602 |
| 0 | $$1 + 0.99 \times 19.5 - 18.0 = 2.305$$ | $$2.305 + 0.9405 \times 2.102 = 4.282$$ | 22.282 |

The A2C n-step advantages for the same data were $$(4.376, 2.092, -0.200)$$. GAE with $$\lambda = 0.95$$ gives $$(4.282, 2.102, -0.200)$$: almost the same, because the horizon is only 3 steps. Over a 128-step rollout the difference is large: the n-step estimate would carry the full noise of 128 rewards into every advantage, while GAE discounts the contribution of distant TD errors by $$0.94^k$$, trusting the critic more as the horizon grows.

### 2.7 Results

8 environments, 128-step rollouts (1,024 transitions per update), 4 epochs, minibatches of 256, Adam at $$2.5 \times 10^{-4}$$:

| Env steps | Mean return (last 20 episodes) | Clip fraction |
|---|---|---|
| 10,240 | 32.8 | 0.00 |
| 30,720 | 129.2 | 0.00 |
| 51,200 | 194.1 | 0.00 |
| 71,680 | 209.7 | 0.00 |
| 92,160 | 404.5 | 0.01 |
| 122,880 | 399.4 | 0.00 |
| 153,600 | 422.9 | 0.00 |

Two readings. First, the clip fraction stays near zero: at this learning rate, sixteen gradient steps per batch never move the policy more than 20 percent on any action, so the clip is a safety net that is not being used. A run at four times the learning rate had clip fractions of 0.2 to 0.7 and learned **slower**, which is the clip doing its job of absorbing an overly aggressive optimiser. Second, PPO is at 400 by 90,000 steps where A2C in part 3 was at 370 at 80,000 and dipped to 74 at 120,000. PPO's curve has no such dip: the ratio and the clip keep each update inside a region where the previous batch is still informative.

### 2.8 Implementation details that matter

Engstrom et al. (2020) showed that most of PPO's advantage over TRPO in published results came from implementation choices rather than the clipped objective. The ones that matter most, all present in the code above or in part 3:

1. **Advantage normalisation** per minibatch.
2. **Orthogonal initialisation** with a tiny gain on the policy output layer.
3. **Separate actor and critic networks** on small control tasks, or careful value loss scaling on shared ones.
4. **Gradient norm clipping** at 0.5.
5. **Adam with epsilon $$10^{-5}$$** and, in longer runs, a linearly decaying learning rate.
6. **Observation and reward normalisation** with running statistics, which this CartPole code skips and which is essential on MuJoCo and Atari.
7. **Value function clipping**, the same clipping idea applied to the critic update. Included in the original implementation, helpful on some tasks and harmful on others.

If PPO is not learning, check these before touching $$\epsilon$$ or $$\lambda$$.

## 3. Strengths and limits

| Pros | Cons |
|---|---|
| Stable: the clip makes catastrophic updates rare | On-policy: each batch is used for a few epochs, then discarded, so sample-hungry compared with SAC or DQN |
| Several gradient steps per batch, so far more efficient than A2C | Many hyperparameters interact: rollout length, epochs, minibatch, clip, learning rate |
| Any action space, discrete or continuous | Sensitive to implementation details more than to the algorithm itself |
| Scales to thousands of parallel environments and to models with billions of parameters | The value network doubles memory, which matters when the policy is a large language model |
| The "just works" default across games, robotics and language models | Needs a cheap source of fresh experience; poorly suited to problems with a fixed dataset |

**Use PPO when** you have a simulator or another cheap way to collect fresh experience, when the action space is continuous or large, when you need a stochastic policy, or when you want the method most likely to work on the first attempt. **Prefer SAC** when environment steps are expensive and actions are continuous. **Prefer DQN variants** for discrete actions with offline data. **Look at GRPO** when the policy is a language model and a value network is too expensive.

## 4. Who uses PPO in production

PPO has the longest deployment list of any RL algorithm.

| Organisation | Application | Note |
|---|---|---|
| OpenAI | ChatGPT, InstructGPT: aligning language models with human preferences | RLHF: a reward model trained on human comparisons, then PPO on the language model with a KL penalty to the pretrained model |
| Anthropic | Claude | RLHF and RL from AI feedback (Constitutional AI), PPO-family policy optimisation |
| OpenAI | OpenAI Five, beating the Dota 2 world champions (2019) | PPO at massive scale: thousands of GPUs, ten months of self-play, 180 years of game time per day |
| OpenAI | Dactyl, solving a Rubik's cube with a robot hand | PPO with extensive domain randomisation in simulation, transferred to hardware |
| Boston Dynamics | Spot's locomotion controller and Atlas behaviours | PPO trained in simulation with domain randomisation, deployed on the robots |
| ANYbotics | ANYmal quadrupeds on industrial inspection sites | PPO sim-to-real, from ETH Zurich's work |
| Agility Robotics, Unitree, Figure | Bipedal and quadruped walking controllers | PPO sim-to-real is the standard recipe for legged locomotion |
| Google | AlphaChip: floorplanning for several generations of TPUs | PPO with a graph neural network policy over chip netlists |
| Tencent | Honor of Kings AI, a mobile MOBA with 100 million daily players | PPO variants with dual clipping and action masking |
| Unity, Ubisoft, EA and game studios | NPC behaviour and automated game testing | PPO is the default algorithm in Unity ML-Agents |
| DeepSeek | DeepSeek-R1 reasoning model | GRPO: PPO's clipped objective with group-normalised rewards instead of a learned value network |
| Microsoft | Project Bonsai industrial control (now retired), used by PepsiCo and others | PPO and SAC behind a machine-teaching interface |

Two things stand out. The first is range: the same algorithm, with the same clipped objective, trains a two-layer network to balance a pole, a graph network to place chips, a transformer with hundreds of billions of parameters to be helpful, and a quadruped to walk on gravel. The second is the direction of recent change: for language models, the value network has become the bottleneck, and PPO's descendants (GRPO, and preference methods such as DPO that skip the RL loop entirely) remove it while keeping the ratio and the clip. The clipped surrogate objective is now one of the most-used loss functions in machine learning, and it is still the half-page idea from the 2017 paper.

## References

- Schulman, Wolski, Dhariwal, Radford and Klimov, *Proximal policy optimization algorithms* (2017).
- Schulman, Levine, Abbeel, Jordan and Moritz, *Trust region policy optimization* (2015).
- Schulman, Moritz, Levine, Jordan and Abbeel, *High-dimensional continuous control using generalized advantage estimation* (2016).
- Engstrom et al., *Implementation matters in deep policy gradients: a case study on PPO and TRPO* (2020).
- Huang et al., *The 37 implementation details of proximal policy optimization* (ICLR blog track, 2022). The best practical reference, and the basis of CleanRL.
- Ouyang et al., *Training language models to follow instructions with human feedback* (2022). RLHF with PPO.
- Shao et al., *DeepSeekMath: pushing the limits of mathematical reasoning in open language models* (2024). GRPO.
- Berner et al., *Dota 2 with large scale deep reinforcement learning* (2019). OpenAI Five.
