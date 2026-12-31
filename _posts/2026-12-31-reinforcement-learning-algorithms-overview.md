---
title: "A Map of Reinforcement Learning Algorithms: What They Are and When to Use Them"
date: 2026-12-31 15:00:00 +0100
categories: [Machine Learning, Reinforcement Learning]
tags: [reinforcement-learning, deep-learning, algorithms, overview]
description: "A guided tour of the main families of reinforcement learning algorithms, from tabular Q-learning to PPO, SAC, MuZero and RLHF, with the strengths, weaknesses and use cases of each."
math: true
mermaid: true
pin: true
---

Reinforcement learning (RL) has a reputation for being a zoo of acronyms. DQN, PPO, SAC, TD3, MuZero, CQL, GRPO... each paper introduces a new one, and it is hard to see how they relate or which one you should reach for.

This post is the map I wish I had when I started. It walks through every major family of RL algorithms, explains the core idea in a few lines, and, most importantly, says **when you should use it and when you should not**. It is not a tutorial on any single method, and it assumes you know what a neural network is.

## The problem RL solves

An **agent** interacts with an **environment** in discrete steps. At each step $$t$$ it observes a state $$s_t$$, picks an action $$a_t$$, receives a reward $$r_t$$, and the environment moves to $$s_{t+1}$$. The agent's behaviour is a **policy** $$\pi(a \mid s)$$. The goal is to maximise the expected **return**, the discounted sum of future rewards:

$$
G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k}, \qquad 0 \le \gamma < 1
$$

Two functions show up everywhere:

- The **state value** $$V^\pi(s) = \mathbb{E}_\pi[G_t \mid s_t = s]$$: how good it is to be in $$s$$ and follow $$\pi$$.
- The **action value** $$Q^\pi(s, a) = \mathbb{E}_\pi[G_t \mid s_t = s, a_t = a]$$: how good it is to take $$a$$ in $$s$$ and then follow $$\pi$$.

They satisfy the **Bellman equation**, which is the engine behind almost every algorithm below:

$$
Q^\pi(s, a) = \mathbb{E}\left[ r_t + \gamma \, Q^\pi(s_{t+1}, a_{t+1}) \right]
$$

Nearly every RL algorithm is an answer to one question: *how do we estimate these quantities, or the policy directly, from sampled experience?*

## The map

Three axes organise the whole field.

1. **Model-free vs model-based.** Does the agent learn a model of the environment's dynamics and plan with it, or does it learn values and policies directly from experience?
2. **Value-based vs policy-based vs actor-critic.** Does the agent learn $$Q$$ and derive a policy from it, learn $$\pi$$ directly, or learn both?
3. **On-policy vs off-policy.** Must the data come from the current policy, or can the agent learn from any data, including old experience and other agents' behaviour?

```mermaid
flowchart TD
    RL[Reinforcement Learning]
    RL --> MF[Model-free]
    RL --> MB[Model-based]
    MF --> VB[Value-based]
    MF --> PG[Policy gradient]
    MF --> AC[Actor-critic]
    VB --> Q[Q-learning, SARSA]
    VB --> DQN[DQN, Double DQN, Dueling, Rainbow]
    PG --> RF[REINFORCE]
    PG --> TR[TRPO, PPO]
    AC --> A2C[A2C / A3C]
    AC --> OFF[DDPG, TD3, SAC]
    MB --> PL[Planning with a known model: AlphaZero]
    MB --> LM[Learned model: Dyna, MBPO, Dreamer, MuZero]
    RL --> OTH[Adjacent families]
    OTH --> IL[Imitation: BC, DAgger, GAIL]
    OTH --> OR[Offline RL: CQL, IQL, Decision Transformer]
    OTH --> MA[Multi-agent: MADDPG, QMIX, MAPPO]
    OTH --> HF[RL for LLMs: RLHF with PPO, DPO, GRPO]
```

The rest of this post goes through each box.

## 1. Tabular methods: the foundations

These assume states and actions are few enough to store a table of values. You will rarely ship one in production, but every deep method is a tabular method with a neural network bolted on, so they are worth understanding.

### Dynamic programming (value iteration, policy iteration)

If you **know the transition model** $$P(s' \mid s, a)$$ and the reward function, you do not need to interact with anything. You sweep over all states and apply the Bellman equation as an update until the values converge, then act greedily.

- **Use when** the environment is small and fully known: inventory problems, small grid worlds, some scheduling and routing problems.
- **Advantages:** exact, guaranteed to converge, no exploration problem.
- **Limits:** requires the model, and cost grows with the number of states, so it dies on anything with a continuous or large state space.

### Monte Carlo methods

Run a full episode, observe the actual return $$G_t$$, and average it into $$V(s_t)$$ or $$Q(s_t, a_t)$$. No model needed.

- **Use when** episodes are short and you want unbiased estimates with zero bootstrapping.
- **Advantages:** simple, unbiased, works with non-Markov states.
- **Limits:** high variance, and you only learn at the end of an episode, so useless for continuing tasks.

### Temporal-difference learning: SARSA and Q-learning

Temporal-difference (TD) learning updates the value after **one step** using the current estimate of the next state's value as a stand-in for the rest of the return. This is **bootstrapping**, and it is the key idea behind most of modern RL.

**SARSA** (on-policy) updates toward the action the agent actually took next:

$$
Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t) \right]
$$

**Q-learning** (off-policy) updates toward the best action, whatever the agent actually did:

$$
Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \right]
$$

The difference matters in practice. SARSA learns the value of the *exploring* policy, so it is more conservative near danger. Q-learning learns the value of the *optimal* policy and tends to be more aggressive.

- **Use when** the state and action spaces are discrete and small enough for a table, or as the conceptual base of a deep method.
- **Advantages:** online, low memory, converges under mild conditions. Q-learning can reuse any data.
- **Limits:** tables do not generalise. Two states that differ by one pixel are treated as unrelated.

## 2. Deep value-based methods: DQN and its descendants

Replace the Q table with a neural network $$Q_\theta(s, a)$$ and you get **Deep Q-Networks** (DQN, Mnih et al. 2015), the method that learned Atari games from pixels.

Naively training a network with the Q-learning update is unstable because the target moves with every update and consecutive samples are correlated. DQN fixed this with two tricks that are now standard everywhere:

- **Experience replay:** store transitions in a buffer and train on random minibatches, which breaks correlation and lets each sample be reused many times.
- **Target network:** compute the bootstrap target with a frozen copy of the network that is updated only every few thousand steps.

A series of improvements followed, each fixing one specific flaw:

| Variant | Fixes | Idea |
|---|---|---|
| Double DQN (2016) | Overestimation of Q values | Select the next action with the online network, evaluate it with the target network |
| Dueling DQN (2016) | Inefficient learning when actions do not matter | Split the network into $$V(s)$$ and advantage $$A(s,a)$$ streams |
| Prioritised replay (2016) | Uniform sampling wastes data | Sample transitions with large TD error more often |
| Noisy nets (2018) | Poor exploration with epsilon-greedy | Add learnable noise to the weights |
| Distributional RL: C51, QR-DQN (2017, 2018) | Learning only the mean return loses information | Predict the full distribution of returns |
| Rainbow (2018) | Everything above | Combine all of them in one agent |

**When to use value-based deep RL**

- The action space is **discrete** and not huge (a few to a few hundred actions). Games, recommendation with a fixed catalogue of actions, traffic light control, discrete resource allocation.
- You care about **sample efficiency** and can afford a replay buffer. DQN variants reuse data far better than on-policy policy gradients.
- You have a simulator or a logged stream of transitions.

**Advantages:** data-efficient, off-policy, well understood, strong on discrete problems.

**Disadvantages:** does not handle continuous actions without discretisation, sensitive to hyperparameters, can be unstable with function approximation, and the greedy policy it produces is deterministic, which is a problem when the task needs stochastic behaviour.

## 3. Policy gradient methods

Instead of learning values and acting greedily, optimise the policy parameters $$\theta$$ directly by gradient ascent on expected return. The **policy gradient theorem** gives the direction:

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\left[ \nabla_\theta \log \pi_\theta(a_t \mid s_t) \, \Psi_t \right]
$$

where $$\Psi_t$$ is some measure of how good the action turned out to be: the return, the advantage, or a learned estimate. Actions that led to higher-than-expected return get more probability, and vice versa.

### REINFORCE (1992)

The purest form: $$\Psi_t = G_t$$, the Monte Carlo return, usually minus a baseline to reduce variance.

- **Use when** teaching or prototyping, or when the problem has very short episodes.
- **Advantages:** trivially simple, works with any action space, unbiased.
- **Limits:** extremely high variance, so it needs enormous amounts of data. Not a practical choice for anything serious.

### Trust Region Policy Optimisation (TRPO, 2015)

Large policy updates can collapse performance and there is no way back. TRPO constrains each update so that the new policy stays within a KL divergence bound of the old one, using a second-order optimiser.

- **Use when** you need the most monotonic improvement guarantee you can get and can afford the computation.
- **Advantages:** stable, theoretically grounded.
- **Limits:** complex to implement, slow, does not play well with architectures that share parameters between policy and value heads.

### Proximal Policy Optimisation (PPO, 2017)

PPO gets most of TRPO's stability with a first-order trick. It maximises a **clipped** objective on the probability ratio $$\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\theta_\text{old}}(a_t \mid s_t)$$:

$$
L(\theta) = \mathbb{E}_t\left[ \min\left( \rho_t \hat{A}_t, \; \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon) \hat{A}_t \right) \right]
$$

The clip removes the incentive to move the ratio outside $$[1-\epsilon, 1+\epsilon]$$, so the policy cannot change too much per batch. Combined with **generalised advantage estimation** (GAE) for $$\hat{A}_t$$, PPO became the default algorithm of the last decade: OpenAI Five, robotics in simulation, and the RLHF stage of ChatGPT all used it.

**When to use policy gradient methods**

- **Continuous or very large action spaces** where a max over actions is impossible.
- You need a **stochastic policy**, for example in partially observable or multi-agent settings.
- You have a **cheap simulator** and can generate millions of steps. On-policy methods throw data away after one or a few gradient steps.
- You want something that **just works** with little tuning. PPO is the safe default.

**Advantages:** stable, simple, scales to many parallel environments, handles any action space.

**Disadvantages:** sample-inefficient compared with off-policy methods, because each batch of experience is used only briefly. If each environment step is expensive (a real robot, a real user), this hurts.

## 4. Actor-critic methods

Actor-critic combines the two previous families. An **actor** (the policy) picks actions and a **critic** (a value function) tells it how good they were, replacing noisy Monte Carlo returns with a lower-variance, bootstrapped estimate. PPO is already an actor-critic in practice. This section covers the ones designed for **continuous control with off-policy data**.

### A2C / A3C (2016)

Synchronous and asynchronous advantage actor-critic. Many workers collect experience in parallel; the advantage $$A(s,a) = Q(s,a) - V(s)$$ weights the policy gradient.

- **Use when** you want a simple on-policy baseline and have many CPU cores. Mostly superseded by PPO.

### Deep Deterministic Policy Gradient (DDPG, 2016)

Think of DDPG as "DQN for continuous actions". A deterministic actor $$\mu_\theta(s)$$ outputs the action, and a critic $$Q_\phi(s, a)$$ is trained with the Q-learning target where the max is replaced by the actor's choice. Replay buffer and target networks from DQN are kept.

- **Advantages:** off-policy, so sample-efficient. Handles continuous actions.
- **Limits:** notoriously brittle. Q overestimation and hyperparameter sensitivity make it fail silently on many tasks. Rarely a first choice today.

### Twin Delayed DDPG (TD3, 2018)

Three fixes to DDPG that together make it reliable:

1. **Twin critics**: take the minimum of two Q networks to counter overestimation.
2. **Delayed policy updates**: update the actor less often than the critics.
3. **Target policy smoothing**: add noise to the target action so the critic does not exploit sharp peaks.

- **Use when** you want a deterministic continuous-control policy and good sample efficiency. Strong on MuJoCo-style locomotion and manipulation.

### Soft Actor-Critic (SAC, 2018)

SAC adds **entropy** to the objective: the agent is rewarded for high return *and* for keeping its policy as random as possible.

$$
J(\pi) = \sum_t \mathbb{E}\left[ r_t + \alpha \, \mathcal{H}(\pi(\cdot \mid s_t)) \right]
$$

The temperature $$\alpha$$ trades off the two, and modern SAC tunes it automatically. Entropy regularisation gives built-in exploration and makes the method remarkably robust to hyperparameters.

- **Use when** the action space is continuous, environment steps are expensive, and you want the most sample-efficient model-free method that is also easy to tune. Real-robot learning, HVAC and energy control, continuous portfolio allocation.
- **Advantages:** very sample-efficient, stable, stochastic policy, few knobs.
- **Limits:** off-policy actor-critics are harder to scale to massive parallelism than PPO, and the replay buffer makes them awkward when the environment changes over time.

### Side by side

| | PPO | TD3 | SAC |
|---|---|---|---|
| Policy type | Stochastic | Deterministic | Stochastic |
| Data | On-policy | Off-policy | Off-policy |
| Sample efficiency | Low | High | High |
| Wall-clock with many envs | Excellent | Good | Good |
| Robustness to hyperparameters | High | Medium | High |
| Discrete actions | Yes | No | Variant exists |
| Default pick for | Simulators, LLM fine-tuning | Deterministic control | Expensive environments |

## 5. Model-based reinforcement learning

Every method above is **model-free**: it never tries to predict what the environment will do next. Model-based methods learn (or are given) a dynamics model $$\hat{P}(s' \mid s, a)$$ and use it to **plan** or to **generate synthetic experience**. The payoff is sample efficiency, often by one or two orders of magnitude. The cost is that errors in the model compound, and the policy will happily exploit them.

### Planning with a known model: AlphaZero (2017)

When the rules are known (chess, Go, shogi), there is nothing to learn about dynamics. AlphaZero combines a neural network that proposes moves and evaluates positions with **Monte Carlo Tree Search** (MCTS), which looks ahead many moves. The search results are used as training targets for the network, which in turn makes the search stronger.

- **Use when** you have a perfect simulator of a discrete decision problem: board games, combinatorial optimisation, theorem proving, chip placement.

### Learned models

- **Dyna (1991)** is the original idea: learn a model from real transitions, then run Q-learning on both real and model-generated transitions.
- **PETS (2018)** learns an ensemble of probabilistic dynamics models and plans directly with sampling-based model predictive control, with no policy network at all. Very sample-efficient on low-dimensional control.
- **MBPO (2019)** learns a model ensemble and uses it to generate **short** rollouts branching from real states, which keeps model error in check, then trains SAC on the mix.
- **World Models (2018), Dreamer and DreamerV3 (2020 to 2023)** learn a compact **latent** dynamics model from pixels and train the policy entirely inside imagined latent trajectories. DreamerV3 solved a wide range of tasks with one set of hyperparameters, including collecting diamonds in Minecraft.
- **MuZero (2020)** is AlphaZero without the rules. It learns a latent model whose only job is to predict rewards, values and policies well enough to support MCTS. It matched AlphaZero on board games and set Atari records.

**When to use model-based RL**

- Environment steps are **very expensive or dangerous**: physical robots, chemical processes, clinical settings.
- You can afford **more compute per step** in exchange for fewer steps.
- The dynamics are reasonably **predictable**. Highly stochastic or adversarial environments make model learning hard.

**Advantages:** best sample efficiency available, the model can be reused across tasks, and planning gives a form of explainability.

**Disadvantages:** model bias, a lot of engineering, more hyperparameters, and asymptotic performance is sometimes below the best model-free methods on the same task.

## 6. Adjacent families you should know

### Imitation learning

When reward is hard to define but demonstrations are easy to collect, learn from the demonstrations.

- **Behaviour cloning (BC)**: supervised learning from state to action. Fast and simple, but small errors compound because the agent drifts into states the expert never visited.
- **DAgger (2011)**: fix the drift by having the expert label the states the learner actually visits, iteratively.
- **GAIL (2016)**: learn a discriminator that tells expert trajectories from the agent's, and use it as a reward. Recovers behaviour that generalises better than BC.

**Use when** you have an expert (a human, a classical controller, a scripted policy) and no good reward. Autonomous driving, robotic manipulation, game bots.

### Offline (batch) RL

You have a **fixed dataset** of logged interactions and cannot collect more. Standard off-policy methods fail because they query Q at actions not present in the data, where Q is wildly wrong, and then exploit those errors.

- **BCQ (2019)** restricts actions to those a generative model says are in-distribution.
- **CQL (2020)** adds a penalty that pushes down Q values of out-of-distribution actions.
- **IQL (2021)** avoids querying unseen actions altogether by using expectile regression on the dataset.
- **Decision Transformer (2021)** reframes RL as sequence modelling: condition a transformer on the desired return and let it predict actions.

**Use when** online interaction is impossible or unethical: healthcare, finance, industrial control with historical logs, improving a deployed recommender from logged data.

### Multi-agent RL

Several agents learn simultaneously, so the environment is non-stationary from each one's point of view.

- **Independent learners** (each agent runs PPO or DQN alone): simple, often a surprisingly strong baseline.
- **MADDPG (2017)**: centralised critics that see all agents' observations and actions, decentralised actors.
- **QMIX (2018)**: for cooperative teams, factorise the joint Q into per-agent Qs with a monotonic mixing network.
- **MAPPO (2022)**: PPO with a centralised value function. Current strong default for cooperative tasks.

**Use when** you have fleets, markets, traffic, team games or negotiation. The usual pattern is **centralised training, decentralised execution**.

### Exploration bonuses

In sparse-reward environments the agent may never stumble on a reward. Intrinsic motivation adds a bonus for novelty.

- **Count-based and pseudo-count** bonuses reward rarely visited states.
- **ICM (2017)** rewards prediction error of a learned forward model.
- **RND (2018)** rewards the error of predicting a fixed random network's output, which decays as states become familiar. Simple and effective, it was the first to score on Montezuma's Revenge.

These are add-ons, not standalone algorithms. Combine them with PPO or DQN.

### Hierarchical RL

Decompose long-horizon tasks into a high-level policy that picks sub-goals or **options** and low-level policies that achieve them. Options framework, Feudal Networks, HIRO. Attractive in theory, finicky in practice, and still an active research area rather than a standard tool.

### Evolution strategies

Not gradient-based RL at all: perturb the policy parameters randomly, evaluate each perturbation, and move toward the better ones. ES (Salimans et al. 2017) matched RL baselines on some tasks with massive parallelism.

**Use when** rewards are extremely sparse or non-differentiable, the horizon is long, and you have thousands of CPUs. Also a sanity-check baseline.

### RL for large language models

The most visible use of RL today is fine-tuning language models from human preferences.

- **RLHF with PPO (2017, 2022)**: train a reward model on human comparisons, then optimise the language model with PPO against that reward plus a KL penalty to the original model. This is how InstructGPT and ChatGPT were trained.
- **DPO (2023)**: skip the reward model and the RL loop entirely. A closed-form derivation turns preference pairs into a simple classification loss on the policy. Cheaper and more stable, slightly less flexible.
- **GRPO (2024)**: PPO without a value network. Sample a group of responses per prompt and use the group's normalised rewards as advantages. Used to train DeepSeek-R1's reasoning with verifiable rewards (does the answer match, does the code pass tests).

**Use when** you want a model to optimise an objective that is easy to judge but hard to specify as a loss: helpfulness, format compliance, correctness of a final answer.

## 7. Who uses RL in production, and with what

RL has a reputation for living in papers and game demos. It does ship, though, and the cases below are all public, either through a paper, an engineering blog or a product announcement. Two things stand out when you line them up. First, the deployed algorithms are a small subset of the zoo: PPO, DQN variants, off-policy policy gradients for recommenders, and model-based planning where a simulator exists. Second, the quiet workhorse of industrial RL is the **contextual bandit**, the one-step special case of RL that most companies run before anything with a horizon.

### Large language models

| Company | Application | Algorithm |
|---|---|---|
| OpenAI | InstructGPT, ChatGPT alignment | RLHF with PPO against a learned reward model, KL penalty to the base model |
| Anthropic | Claude | RLHF plus RL from AI feedback (Constitutional AI), PPO-family policy optimisation |
| Meta | Llama 3 instruction tuning | Rejection sampling plus DPO, no online RL loop |
| DeepSeek | DeepSeek-R1 reasoning | GRPO with verifiable rewards (answer matching, unit tests) |
| Google DeepMind | Gemini | RLHF, details not fully public |

This is the largest-scale use of RL in history by compute, and it pushed the field toward critic-free methods (DPO, GRPO) because a value network the size of the policy is expensive.

### Recommendation, search and advertising

| Company | Application | Algorithm |
|---|---|---|
| YouTube (Google) | Video recommendations | REINFORCE with top-K off-policy correction, trained on logged data (Chen et al. 2019) |
| YouTube (Google) | Slate recommendation | SlateQ, a DQN variant that decomposes the slate Q value into per-item values |
| Alibaba | Taobao search ranking | Deterministic policy gradient (DDPG-style) over ranking weights, trained partly in a learned simulator of users |
| Alibaba | Display advertising bidding | DQN-based bidding under budget constraints |
| JD.com | Product recommendations | DQN-style agents using positive and negative feedback (DEERS) |
| Netflix | Artwork personalisation | Contextual bandits (Thompson sampling, epsilon-greedy), evaluated with off-policy replay |
| Spotify | Home page recommendations | Contextual bandits (the BaRT system) |
| Microsoft | Azure Personalizer, MSN headlines | Contextual bandits with Vowpal Wabbit, inverse propensity scoring for offline evaluation |
| Meta | Notification sending, video bitrate | The Horizon / ReAgent platform with discrete-action DQN variants, trained offline on logged data |

The pattern here is almost always **off-policy learning from logs**, because you cannot let an exploratory policy loose on hundreds of millions of users. Bandits dominate because the horizon is short and the counterfactual evaluation theory is mature.

### Logistics and marketplaces

| Company | Application | Algorithm |
|---|---|---|
| DiDi Chuxing | Order dispatching and driver repositioning | Spatio-temporal value functions learned with TD updates, combined with a matching solver (KDD 2018, deployed across Chinese cities) |
| Amazon | Inventory and buying decisions | Deep policy learned by backpropagating through a differentiable supply chain simulator, benchmarked against PPO-style baselines |
| Instacart, Uber, Lyft | Dispatch, pricing, ETA incentives | Mostly bandits and value-based dispatch heuristics, with full RL in pilots |

### Robotics and physical systems

| Company | Application | Algorithm |
|---|---|---|
| Boston Dynamics | Spot locomotion, Atlas behaviours | PPO trained in simulation with domain randomisation, transferred to hardware |
| ANYbotics | ANYmal quadruped locomotion | PPO sim-to-real (originating in ETH Zurich's work), running on commercial inspection robots |
| Agility Robotics, Unitree, Figure | Bipedal and quadruped walking | PPO sim-to-real, the de facto standard for legged locomotion |
| OpenAI (Dactyl, 2019) | In-hand cube manipulation | PPO with massive domain randomisation; a research system but the template for later work |
| Covariant | Warehouse picking | Deep imitation learning combined with RL fine-tuning on a foundation model for robotics |
| Wayve | Autonomous driving | Started with DDPG learning to lane-follow on a real car in a day, now end-to-end models with RL components |
| Google DeepMind | Data centre cooling | Model-based control with learned dynamics and safety constraints, reported 30 to 40 percent cooling energy savings |
| Google (Loon) | Stratospheric balloon navigation | Distributional RL (QR-DQN) deployed in the balloon fleet (Nature 2020) |
| Siemens | Gas turbine combustion control | Model-based RL with recurrent dynamics models, reported in commercial turbines |
| DeepMind and EPFL | Tokamak plasma shape control | MPO, an off-policy actor-critic, controlling a real fusion reactor (Nature 2022) |

Robotics has converged hard on **PPO plus simulation**. The algorithm is less important than the simulator quality and the domain randomisation recipe.

### Chip design, compilers and infrastructure

| Company | Application | Algorithm |
|---|---|---|
| Google | AlphaChip, TPU floorplanning | Policy gradient (PPO) with a graph neural network policy, used in several TPU generations |
| NVIDIA | PrefixRL, arithmetic circuit design | Q-learning variant; NVIDIA reported thousands of AI-designed circuits in the Hopper GPU |
| Google DeepMind | AlphaDev, faster sorting routines | AlphaZero-style search, results merged into LLVM libc++ |
| Google DeepMind | VP9 video compression on YouTube | MuZero for rate control, reported 4 percent bitrate reduction |
| Google | Device placement and compiler optimisation | Policy gradient methods, several internal deployments |

### Games

| Company | Application | Algorithm |
|---|---|---|
| Sony AI | Gran Turismo Sophy, shipped in GT7 | QR-SAC, a distributional variant of Soft Actor-Critic (Nature 2022) |
| Google DeepMind | AlphaGo, AlphaZero, AlphaStar | MCTS with policy and value networks; AlphaStar used actor-critic with population-based training |
| OpenAI | OpenAI Five (Dota 2) | PPO at enormous scale, thousands of GPUs for months |
| Tencent | Honor of Kings AI | PPO variants with dual-clip and action masking |
| Ubisoft, EA | Game testing and NPC behaviour | PPO and SAC through engine integrations such as Unity ML-Agents |

### Finance

| Company | Application | Algorithm |
|---|---|---|
| JPMorgan | LOXM trade execution | Deep RL for order execution, trained on historical and simulated order books |
| Hedge funds and market makers | Execution, hedging, market making | Mostly undisclosed; published work favours DQN and policy gradient variants with heavy risk constraints |

### What the production record tells you

- **Bandits first.** If your problem can be framed as a one-step decision with immediate feedback, do that. It is where most of the commercial value of "RL" has come from.
- **Off-policy and offline methods for anything user-facing.** Exploration on live traffic is rarely acceptable, so companies learn from logs and validate with off-policy estimators before any A/B test.
- **PPO in simulation for anything physical.** The sim-to-real recipe is mature; the algorithm is almost never the bottleneck.
- **Model-based planning where a simulator or the rules exist.** Chips, compilers, video codecs and games all have one.
- **RLHF-style methods for objectives you can judge but not write down.** Language models are the obvious case, and the same idea is spreading to code generation and agents.

## 8. Choosing an algorithm: a decision guide

Start from the constraints of your problem, not from the algorithm you find most elegant.

| Your situation | Reach for | Avoid |
|---|---|---|
| Small discrete problem, known model | Value or policy iteration | Anything deep |
| Discrete actions, simulator available | PPO, or DQN / Rainbow for sample efficiency | DDPG, TD3 |
| Continuous actions, cheap simulator, many cores | PPO | REINFORCE |
| Continuous actions, expensive steps | SAC, then TD3 | On-policy methods |
| Real robot or physical system, very few samples | Model-based: MBPO, Dreamer, PETS | PPO |
| Perfect simulator of a discrete game or puzzle | AlphaZero / MuZero | Model-free from scratch |
| Only a fixed dataset, no interaction | Offline RL: IQL, CQL, Decision Transformer | Standard DQN or SAC on the logs |
| Demonstrations but no reward | BC first, then DAgger or GAIL | Reward hacking from a hand-made reward |
| Sparse reward, agent never finds it | PPO or DQN plus RND or curiosity | Plain epsilon-greedy |
| Many cooperating agents | MAPPO, QMIX | Treating it as one giant agent |
| Fine-tuning a language model on preferences | DPO to start, GRPO or PPO for verifiable rewards | Reward models you cannot validate |
| You are not sure | PPO | Anything you cannot debug |

A few rules of thumb that hold across the board:

- **On-policy for simulators, off-policy for the real world.** Data cost decides this axis almost alone.
- **Discrete actions favour value-based, continuous favour actor-critic.** The max over actions is the dividing line.
- **Model-based when samples are precious, model-free when compute is cheap.**
- **Start with the simplest thing that fits** and only move along the complexity ladder when you have evidence it is needed.

## 9. Practical advice that matters more than the algorithm

The algorithm choice is often worth less than the following.

1. **Use a maintained implementation.** Stable-Baselines3, CleanRL and RLlib exist because RL is full of subtle implementation details (observation normalisation, advantage normalisation, gradient clipping, orthogonal initialisation) that change results more than the choice between PPO and TRPO.
2. **Run several seeds.** RL results have high variance. Three to five seeds is the minimum to tell two methods apart.
3. **Normalise observations and rewards.** Unnormalised inputs are the most common cause of "it does not learn at all".
4. **Shape the reward carefully.** The agent will exploit any loophole. A dense, well-scaled reward helps, a cleverly engineered one usually backfires.
5. **Log everything.** Episode return, episode length, entropy, value loss, explained variance, KL between updates. Most failures are visible in these curves long before the return curve tells you.
6. **Check the environment first.** A random policy and a hand-written heuristic are the two baselines every RL project needs.

## Further reading

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition. The textbook, free online.
- OpenAI *Spinning Up in Deep RL*. The best short introduction to the deep methods, with clean reference code.
- CleanRL. Single-file implementations of most algorithms above, ideal for reading.
- Stable-Baselines3 documentation. Reliable implementations and a very honest page on which algorithm to use.
- Lilian Weng, *A (Long) Peek into Reinforcement Learning* and *Policy Gradient Algorithms*. Thorough blog surveys.

RL rewards patience. Pick one family, implement one algorithm from scratch on a toy problem, then switch to a library for real work. The map above should at least tell you where you are standing.
