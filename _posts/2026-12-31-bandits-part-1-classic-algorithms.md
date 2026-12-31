---
title: "Bandits, part 1: the simplest reinforcement learning problem"
date: 2026-12-31 16:00:00 +0100
categories: [Machine Learning, Reinforcement Learning]
tags: [bandits, reinforcement-learning, exploration, python]
description: "Multi-armed bandits from scratch: the exploration dilemma, regret, and the classic algorithms (epsilon-greedy, UCB1, Thompson sampling, EXP3) with tested Python code, when to use each, and their strengths and weaknesses."
math: true
mermaid: true
---

This is the first of three posts on bandit algorithms.

1. **Classic bandits** (this post): the problem, regret, epsilon-greedy, UCB, Thompson sampling, EXP3.
2. [Contextual bandits]({% post_url 2026-12-31-bandits-part-2-contextual %}): LinUCB, linear Thompson sampling, and what to do when the world is not linear.
3. [Bandits in production]({% post_url 2026-12-31-bandits-part-3-production %}): offline evaluation, drift, delayed rewards, constraints, monitoring.

In the [map of RL algorithms]({% post_url 2026-12-31-reinforcement-learning-algorithms-overview %}) I claimed that most of the commercial value of "reinforcement learning" has come from bandits. This series explains why, and how they work, down to the code.

All code is plain NumPy and was run before being pasted here. The numbers quoted are from those runs.

## 1. The problem

You stand in front of $$K$$ slot machines. Each one pays out according to a probability distribution you do not know. You have $$T$$ coins. How do you play to leave with the most money?

Every pull teaches you something about one machine and nothing about the others. If you always pull the machine that has paid best so far, you may be stuck on a mediocre one because the truly best machine had a bad start. If you keep trying every machine, you waste coins on the bad ones. This is the **exploration vs exploitation** dilemma, and the bandit problem is its purest form.

Formally, at each round $$t = 1, \dots, T$$:

1. you choose an **arm** $$a_t \in \{1, \dots, K\}$$,
2. you observe a **reward** $$r_t \sim \nu_{a_t}$$ drawn from that arm's unknown distribution,
3. you learn nothing about the arms you did not pull.

Point 3 is what makes this different from supervised learning, where you see the label whatever you predicted. It is called **partial feedback** or **bandit feedback**.

### Where bandits sit

A bandit is a Markov decision process with a single state. There is no "next state" that depends on your action, so there is no planning, no credit assignment over time, no value function to bootstrap. It is reinforcement learning with the hardest part removed, and that is exactly why it works so well in practice.

| | A/B test | Bandit | Full RL |
|---|---|---|---|
| Decisions per episode | 1 | 1 | Many |
| Adapts during the experiment | No | Yes | Yes |
| Actions change future states | No | No | Yes |
| Data needed | Medium | Low to medium | High |
| Theory and guarantees | Strong | Strong | Weak |
| Typical use | Pick a winner once | Keep picking the best option | Control a system over time |

Rule of thumb: if the outcome of one decision does not change the situation of the next decision, you have a bandit. If it does, you need RL or you need to accept a bandit as an approximation.

## 2. Regret: how we keep score

We cannot measure "how much money I left on the table" in real life, but we can define it. Let $$\mu_a = \mathbb{E}[r \mid a]$$ be the mean reward of arm $$a$$ and $$\mu^* = \max_a \mu_a$$ the mean of the best arm. The **cumulative regret** after $$T$$ rounds is

$$
R_T = \sum_{t=1}^{T} \left( \mu^* - \mu_{a_t} \right) = \sum_{a} \Delta_a \, N_a(T)
$$

where $$\Delta_a = \mu^* - \mu_a$$ is the **gap** of arm $$a$$ and $$N_a(T)$$ is how many times it was pulled. Regret is the price of not knowing the best arm from the start.

The shape of $$R_T$$ as a function of $$T$$ tells you whether an algorithm learns:

- **Linear regret**, $$R_T \propto T$$: the algorithm keeps making the same mistake forever. Pure random play and pure greedy play are both here (greedy can lock onto a wrong arm with a fixed probability).
- **$$\sqrt{T}$$ regret**: the typical worst-case guarantee, when gaps can be arbitrarily small.
- **$$\log T$$ regret**: the best achievable when gaps are fixed. Lai and Robbins (1985) proved a lower bound of roughly $$\sum_a \Delta_a^{-1} \log T$$, and UCB and Thompson sampling both reach it up to constants.

In practice you plot cumulative regret and want a curve that **flattens**. On a synthetic problem where you know $$\mu_a$$ you can compute it exactly. On real data you cannot, which is why part 3 is about offline evaluation.

## 3. The map of bandit problems

```mermaid
flowchart TD
    B[Bandit problems]
    B --> S[Stochastic: rewards drawn from fixed distributions]
    B --> A[Adversarial: rewards chosen by an opponent]
    S --> NC[No context: epsilon-greedy, UCB1, Thompson]
    S --> C[Contextual: LinUCB, LinTS, neural bandits]
    S --> NS[Non-stationary: discounted and sliding-window UCB]
    S --> CB[Combinatorial and slate: pick several arms at once]
    S --> BAI[Best-arm identification: find the winner, regret does not matter]
    A --> EXP3[EXP3 and variants]
    B --> D[Dueling: feedback is a preference between two arms]
```

This post covers the stochastic non-contextual algorithms and EXP3. Part 2 covers the contextual box. Part 3 touches the rest.

## 4. The environment we test on

```python
import numpy as np

class BernoulliBandit:
    """K arms, each paying 1 with an unknown probability p_k, else 0."""

    def __init__(self, probs, seed=0):
        self.probs = np.asarray(probs, dtype=float)
        self.rng = np.random.default_rng(seed)
        self.best = self.probs.max()

    def pull(self, k):
        return float(self.rng.random() < self.probs[k])

    def regret(self, k):
        return self.best - self.probs[k]
```

Bernoulli rewards (click or no click, booked or not booked) are the most common case in industry. The `regret` method exposes the true gap, which the agent never sees. Our test problem uses five arms with success probabilities 0.10, 0.12, 0.15, 0.20 and 0.25, so the best arm is only 5 points better than the runner-up. Small gaps make exploration genuinely hard.

Every agent below exposes the same two methods: `select()` returns an arm, `update(k, reward)` records what happened.

## 5. Epsilon-greedy

**Idea.** With probability $$\epsilon$$ pick an arm at random, otherwise pick the arm with the highest observed mean.

```python
class EpsilonGreedy:
    def __init__(self, n_arms, epsilon=0.1, seed=0):
        self.epsilon = epsilon
        self.counts = np.zeros(n_arms)
        self.means = np.zeros(n_arms)
        self.rng = np.random.default_rng(seed)

    def select(self):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(self.means)))
        return int(np.argmax(self.means))

    def update(self, k, reward):
        self.counts[k] += 1
        self.means[k] += (reward - self.means[k]) / self.counts[k]
```

**The lines that matter.**

- `self.means[k] += (reward - self.means[k]) / self.counts[k]` is the **incremental mean**. It is algebraically identical to recomputing the average from scratch, but needs no history. This update, "move the estimate toward the new observation by a step of $$1/n$$", is the seed of every temporal-difference method in RL. Replace $$1/n$$ with a constant step size and you get a mean that forgets, which is what you want when the world drifts.
- `np.argmax(self.means)` breaks ties by picking the first arm. With means initialised at zero and a reward that is sometimes zero, this biases early play toward low-index arms. Harmless here, but in production you want random tie-breaking.


**Step by step.**

- *Initialise*: for every arm, $$N_a = 0$$ and $$\hat{\mu}_a = 0$$.
- *Each round*: draw $$u \sim \text{Uniform}(0, 1)$$. If $$u < \epsilon$$, play a uniformly random arm; otherwise play $$\arg\max_a \hat{\mu}_a$$.
- *Update* (only the arm played): $$N_a \leftarrow N_a + 1$$, then $$\hat{\mu}_a \leftarrow \hat{\mu}_a + (r - \hat{\mu}_a) / N_a$$.

**A small example.** One arm is pulled three times and pays 1, 0, 1. The incremental mean does this:

| Pull $$n$$ | Reward $$r$$ | $$(r - \hat{\mu}) / n$$ | New $$\hat{\mu}$$ |
|---|---|---|---|
| 1 | 1 | $$(1 - 0) / 1 = 1$$ | 1.000 |
| 2 | 0 | $$(0 - 1) / 2 = -0.5$$ | 0.500 |
| 3 | 1 | $$(1 - 0.5) / 3 = 0.167$$ | 0.667 |

After three pulls the estimate is $$2/3$$, exactly the plain average, without ever storing the three rewards. Now suppose a second arm has $$\hat{\mu} = 0.7$$ from 100 pulls and $$\epsilon = 0.1$$. At the next round there is a 90 percent chance the second arm is played (it has the higher mean), and a 10 percent chance a random arm is drawn, which means a 5 percent chance of playing the first one. That 5 percent never changes, even after a million rounds: the algorithm cannot tell that it already knows enough.

**Knob.** $$\epsilon$$. Fixed $$\epsilon$$ gives linear regret, because you keep exploring at rate $$\epsilon$$ forever, even when you already know the answer. A decaying schedule, for example $$\epsilon_t = \min(1, cK / (d^2 t))$$, recovers logarithmic regret in theory but adds two constants to tune.

| Pros | Cons |
|---|---|
| Trivial to implement and explain to anyone | Explores uniformly: a terrible arm gets as many exploration pulls as a promising one |
| Works with any reward model, including a neural network | Fixed $$\epsilon$$ never stops paying for exploration |
| Exploration rate is explicit, easy to cap for safety | Sensitive to initialisation and to $$\epsilon$$ |

**Use it when** you need something today, the number of arms is small, and you can afford to waste $$\epsilon$$ of your traffic. It is also the default exploration strategy around a complex reward model when the bonus-based methods below do not apply.

## 6. UCB1: optimism in the face of uncertainty

**Idea.** Do not pick the arm with the best mean. Pick the arm with the best **plausible** mean. For each arm, compute an upper confidence bound on its true mean, and play the arm with the highest bound. An arm that has been pulled rarely has a wide interval, hence a high bound, hence it gets tried. Once tried enough, its interval shrinks and it is only played if it is genuinely good.

The UCB1 index (Auer, Cesa-Bianchi and Fischer 2002) is

$$
\text{UCB}_a(t) = \hat{\mu}_a + \sqrt{\frac{c \, \ln t}{N_a(t)}}
$$

The bonus comes from Hoeffding's inequality: for rewards in $$[0, 1]$$, the probability that the true mean exceeds the empirical mean by more than $$\sqrt{\ln(1/\delta) / (2 N_a)}$$ is at most $$\delta$$. Setting $$\delta = t^{-4}$$ gives the $$\sqrt{2 \ln t / N_a}$$ of the original paper. The $$\ln t$$ in the numerator means the bonus grows slowly for arms you neglect, so no arm is abandoned forever; the $$N_a$$ in the denominator means it shrinks as you learn.

```python
class UCB1:
    def __init__(self, n_arms, c=2.0):
        self.c = c
        self.counts = np.zeros(n_arms)
        self.means = np.zeros(n_arms)
        self.t = 0

    def select(self):
        self.t += 1
        untried = np.where(self.counts == 0)[0]
        if len(untried) > 0:
            return int(untried[0])
        bonus = np.sqrt(self.c * np.log(self.t) / self.counts)
        return int(np.argmax(self.means + bonus))

    def update(self, k, reward):
        self.counts[k] += 1
        self.means[k] += (reward - self.means[k]) / self.counts[k]
```

**The lines that matter.**

- The `untried` block plays every arm once before anything else. Mathematically the bonus is infinite for $$N_a = 0$$; this just avoids dividing by zero.
- `bonus = np.sqrt(self.c * np.log(self.t) / self.counts)` is the whole algorithm. Note that it is **deterministic**: given the same history, UCB1 always makes the same choice. That is a feature for debugging and a problem when many decisions are made in a batch before any update, since every decision in the batch will pick the same arm. Part 3 comes back to this.
- `self.means + bonus` is the optimistic estimate. The arm that wins is either good or uncertain, never both bad and well known.


**Step by step.**

- *Initialise*: play each arm once. Set $$t = K$$, $$N_a = 1$$, $$\hat{\mu}_a$$ = that first reward.
- *Each round*: $$t \leftarrow t + 1$$. For each arm compute $$\text{UCB}_a = \hat{\mu}_a + \sqrt{c \ln t / N_a}$$. Play $$\arg\max_a \text{UCB}_a$$.
- *Update* (only the arm played): $$N_a \leftarrow N_a + 1$$, $$\hat{\mu}_a \leftarrow \hat{\mu}_a + (r - \hat{\mu}_a) / N_a$$. The bonus of every arm changes at the next round because $$t$$ moved, but only the played arm's $$N_a$$ and mean move.

**A small example.** Three arms, $$c = 2$$. The three initial pulls return 1, 0, 0. At $$t = 4$$ every arm has been pulled once, so every bonus is $$\sqrt{2 \ln 4 / 1} = 1.665$$:

| $$t$$ | $$\hat{\mu}$$ | $$N$$ | Bonus | UCB | Play |
|---|---|---|---|---|---|
| 4 | (1.00, 0, 0) | (1, 1, 1) | (1.665, 1.665, 1.665) | (2.665, 1.665, 1.665) | arm 0 |
| 5 | (0.50, 0, 0) | (2, 1, 1) | (1.269, 1.794, 1.794) | (1.769, 1.794, 1.794) | arm 1 |

At $$t = 4$$ arm 0 wins on its mean. It pays 0, its mean drops to 0.5 and its bonus shrinks because $$N_0$$ went from 1 to 2, while the bonuses of arms 1 and 2 grew slightly because $$\ln t$$ grew. Their UCB (1.794) now beats arm 0's (1.769) by a hair, so arm 1 gets a second chance even though its only observed reward was 0. That is the mechanism: a neglected arm's bound rises slowly with $$\ln t$$ until it is retried.

Push the example further: if arm 0 is played and pays 1 on every round until $$t = 11$$, its mean is 0.857 with $$N_0 = 7$$ and its bonus has fallen to 0.828, UCB 1.685. Arms 1 and 2, still at one pull each, have a bonus of $$\sqrt{2 \ln 11} = 2.19$$ and UCB 2.19. They win. UCB1 insists on a second look at an arm that returned 0 once, even against an arm that is 6 for 7. With $$c = 0.5$$ their bonus would be 1.095, UCB 1.095, and arm 0 at 1.271 would keep playing. That is what the table of $$c$$ values below measures at scale.

**Knob.** $$c$$, the width of the confidence interval. The theoretical $$c = 2$$ assumes rewards spread over the whole $$[0, 1]$$ interval. Bernoulli rewards with means around 0.2 have a variance of about 0.16, far less than the worst case of 0.25, so the theoretical bonus is too wide and the algorithm over-explores. On our test problem:

| $$c$$ | Regret at 1,000 rounds | Regret at 5,000 rounds |
|---|---|---|
| 2.0 (textbook) | 61.5 | 200.7 |
| 1.0 | 53.1 | 151.0 |
| 0.5 | 42.8 | 93.4 |
| 0.25 | 31.0 | 67.9 |

Shrinking $$c$$ by a factor of 8 cut regret by a factor of 3. This is the single most common reason people conclude "UCB does not work": they used the textbook constant on a problem with low-variance rewards. **KL-UCB** (Garivier and Cappé 2011) fixes this properly by using a Bernoulli-specific confidence interval, and **UCB-V** uses the empirical variance.

| Pros | Cons |
|---|---|
| Logarithmic regret with a proof | Bonus calibrated for worst-case variance, usually too wide |
| No randomness, fully reproducible | Deterministic, so batches of decisions collapse onto one arm |
| Exploration is targeted: uncertain arms, not all arms | Needs rewards bounded in a known range |
| Easy to extend with context (LinUCB, part 2) | Harder to combine with arbitrary reward models |

**Use it when** you want a principled, reproducible baseline, your rewards are bounded, and decisions are updated one at a time or in small batches. Tune $$c$$ on a simulation first.

## 7. Thompson sampling: play your belief

**Idea.** Keep a probability distribution over each arm's true mean. At each round, draw one sample from each distribution and play the arm whose sample is highest. An arm you are unsure about will sometimes draw a high sample and be played; an arm you know is bad almost never will.

This is the oldest bandit algorithm (Thompson 1933) and, since around 2011, the most used one in industry. For Bernoulli rewards the posterior is a Beta distribution, and the update is counting:

$$
\mu_a \sim \text{Beta}(\alpha_a, \beta_a), \qquad \alpha_a \leftarrow \alpha_a + r, \quad \beta_a \leftarrow \beta_a + (1 - r)
$$

```python
class ThompsonBernoulli:
    def __init__(self, n_arms, seed=0):
        self.alpha = np.ones(n_arms)   # successes + 1
        self.beta = np.ones(n_arms)    # failures + 1
        self.rng = np.random.default_rng(seed)

    def select(self):
        samples = self.rng.beta(self.alpha, self.beta)
        return int(np.argmax(samples))

    def update(self, k, reward):
        self.alpha[k] += reward
        self.beta[k] += 1 - reward
```

**The lines that matter.**

- `np.ones(n_arms)` for both parameters is a $$\text{Beta}(1, 1)$$ prior, which is uniform on $$[0, 1]$$. If you know click rates are around 2 percent, start with $$\text{Beta}(2, 98)$$ and the algorithm skips weeks of learning. Priors are the cheapest form of warm start.
- `self.rng.beta(self.alpha, self.beta)` is the only place randomness enters, and it is exactly the right amount: an arm is played with probability equal to the posterior probability that it is the best. This property, called **probability matching**, is why Thompson sampling handles batched decisions gracefully. A batch of 1,000 decisions will spread across arms in proportion to how likely each one is to be best.
- The `update` is literally counting successes and failures. State is two numbers per arm. You can store it in a config file.


**Step by step.**

- *Initialise*: for every arm, $$\alpha_a = 1$$, $$\beta_a = 1$$ (uniform prior).
- *Each round*: for every arm draw $$\tilde{\mu}_a \sim \text{Beta}(\alpha_a, \beta_a)$$. Play $$\arg\max_a \tilde{\mu}_a$$.
- *Update* (only the arm played): if $$r = 1$$ then $$\alpha_a \leftarrow \alpha_a + 1$$, else $$\beta_a \leftarrow \beta_a + 1$$.

**A small example.** Two arms. Arm A has been played twice and paid both times, so it is at $$\text{Beta}(3, 1)$$, posterior mean 0.75. Arm B has been played once and paid nothing, $$\text{Beta}(1, 2)$$, posterior mean 0.33. A greedy rule would never touch B again. Thompson sampling draws one value from each posterior and plays the larger:

| Draw | $$\tilde{\mu}_A$$ | $$\tilde{\mu}_B$$ | Play |
|---|---|---|---|
| 1 | 0.844 | 0.657 | A |
| 2 | 0.351 | 0.032 | A |
| 3 | 0.812 | 0.462 | A |

Three draws, three times A. But B's posterior is wide (one observation), so its sample sometimes lands above A's. Averaging over many draws, B is chosen in **10 percent** of rounds. That 10 percent is exactly the posterior probability that B is actually the better arm given three observations. Nobody set it; it falls out of the two Beta distributions. If B is played and pays 1, it moves to $$\text{Beta}(2, 2)$$, mean 0.5, and its share rises; if it pays 0 again, $$\text{Beta}(1, 3)$$, mean 0.25, and its share drops to a few percent. Exploration decays on its own, arm by arm, at the rate the evidence justifies.

**Knob.** None, apart from the prior. That is its main practical advantage.

For non-Bernoulli rewards, use a Gaussian with unknown mean: the posterior mean is the sample mean and the posterior variance is $$\sigma^2 / N_a$$. Sampling from it gives the same algorithm with the same two-line update.

| Pros | Cons |
|---|---|
| Empirically the best of the classic methods, consistently | Randomised: two runs on the same data differ, harder to debug |
| No exploration parameter | Needs a conjugate prior or an approximation for exotic rewards |
| Handles batches and delays naturally | Theory came 80 years after the algorithm (Agrawal and Goyal 2012) |
| Priors encode domain knowledge | Can over-explore with a badly specified prior |

**Use it when** in doubt. It is the right default for a non-contextual bandit, and its linear extension is a strong default for a contextual one.

## 8. Results

All four agents, 20 random seeds, average cumulative regret:

| Agent | Regret at 1,000 rounds | Regret at 5,000 rounds |
|---|---|---|
| Epsilon-greedy, $$\epsilon = 0.1$$ | 40.8 | 97.9 |
| Epsilon-greedy, $$\epsilon = 0.01$$ | 54.0 | 109.6 |
| UCB1, $$c = 2$$ | 61.5 | 200.7 |
| UCB1, $$c = 0.25$$ | 31.0 | 67.9 |
| Thompson sampling | 27.5 | 53.0 |

Three lessons.

1. **Thompson sampling wins without tuning.** It is ahead at every horizon.
2. **Tuning matters more than the algorithm.** UCB1 ranges from worst to second-best on one constant. Epsilon-greedy with a small epsilon explores too little early (regret 54 at 1,000) but catches up later (109 at 5,000 versus 98) because it wastes less traffic in steady state. Neither extreme is right.
3. **Regret grows for everyone.** 50 to 200 units of regret on 5,000 rounds means 1 to 4 percent of the reward of an oracle that knew the answer. That is the cost of learning; the point is that it is far cheaper than a fixed A/B test that sends 20 percent of traffic to each of five arms for the whole period (regret about 0.4 per round, 2,000 at 5,000 rounds).

The harness that produced these numbers:

```python
def run(agent_factory, probs, horizon=5000, seeds=20):
    curves = []
    for s in range(seeds):
        env = BernoulliBandit(probs, seed=s)
        agent = agent_factory(len(probs), s)
        regret = np.zeros(horizon)
        total = 0.0
        for t in range(horizon):
            k = agent.select()
            r = env.pull(k)
            agent.update(k, r)
            total += env.regret(k)
            regret[t] = total
        curves.append(regret)
    return np.mean(curves, axis=0)
```

Averaging over seeds is not optional. A single run of a bandit is a random variable with high variance, and comparisons on one seed are noise.

## 9. Other classic algorithms worth knowing

**Softmax / Boltzmann exploration.** Play arm $$a$$ with probability $$\propto \exp(\hat{\mu}_a / \tau)$$. Smoother than epsilon-greedy because bad arms get less exploration than good ones, but the temperature $$\tau$$ is scale-dependent and hard to set. Mostly superseded by Thompson sampling.

**Gradient bandit.** Learn a preference $$H_a$$ per arm by stochastic gradient ascent on expected reward, with a softmax policy. It is REINFORCE on a one-state problem and a good way to understand policy gradients. Rarely used on its own.

**Successive elimination.** Play all surviving arms in round-robin, drop any arm whose upper bound falls below another arm's lower bound. Clean theory, useful when you want to **identify the best arm** and then stop, rather than minimise regret along the way. That is **best-arm identification**, a different objective: a clinical trial wants the right drug at the end, not the fewest sick patients during the trial. Algorithms there include LUCB, Track-and-Stop and the racing algorithms.

**EXP3: when the rewards are adversarial.** Everything above assumes rewards are drawn from fixed distributions. If an opponent (a competitor, a market, a fraudster) chooses rewards after seeing your strategy, means are meaningless. EXP3 (Auer et al. 2002) maintains weights $$w_a$$, plays arm $$a$$ with probability $$p_a \propto w_a$$ mixed with a little uniform exploration, and after observing $$r_t$$ updates only the played arm with an **importance-weighted** reward $$\hat{r} = r_t / p_{a_t}$$:

$$
w_{a_t} \leftarrow w_{a_t} \exp\!\left( \frac{\eta \, r_t}{p_{a_t}} \right)
$$

Dividing by $$p_{a_t}$$ makes the estimate unbiased for all arms even though only one was observed. The same trick, inverse propensity weighting, is the foundation of offline evaluation in part 3. EXP3 guarantees $$O(\sqrt{T K \ln K})$$ regret against **any** sequence of rewards, at the price of being much worse than UCB or Thompson when the world is actually stochastic.


**Step by step** (with exploration rate $$\gamma$$ and learning rate $$\eta$$).

- *Initialise*: $$w_a = 1$$ for every arm.
- *Each round*: compute $$p_a = (1 - \gamma) \, w_a / \sum_b w_b + \gamma / K$$. Draw $$a_t \sim p$$. Observe $$r_t$$.
- *Update* (only the arm played): $$\hat{r} = r_t / p_{a_t}$$, then $$w_{a_t} \leftarrow w_{a_t} \exp(\eta \hat{r})$$.

**A small example.** Two arms, $$\gamma = 0.1$$, $$\eta = 0.1$$. Both weights start at 1, so $$p = (0.5, 0.5)$$.

| Round | $$p$$ before | Play | $$r$$ | $$\hat{r} = r / p_a$$ | $$w$$ after | $$p$$ after |
|---|---|---|---|---|---|---|
| 1 | (0.500, 0.500) | arm 0 | 1.0 | $$1 / 0.5 = 2.0$$ | (1.221, 1.000) | (0.545, 0.455) |
| 2 | (0.545, 0.455) | arm 1 | 0.5 | $$0.5 / 0.455 = 1.10$$ | (1.221, 1.116) | (0.520, 0.480) |

Round 2 is the point. Arm 1 earned half as much as arm 0 did in round 1, but it was less likely to be played (0.455 against 0.5), so its reward is inflated to 1.10 rather than 0.5. Over many rounds that inflation exactly compensates for the rounds where arm 1 was not played, and the expected estimate for every arm equals its true cumulative reward. The $$\gamma / K$$ floor keeps every $$p_a$$ above 5 percent, so no $$\hat{r}$$ can blow up beyond $$1 / 0.05 = 20$$.

**Use EXP3 when** you genuinely face an adaptive opponent: adversarial routing, some auction settings, security games. If you are not sure the world is adversarial, it is not, and you should use Thompson sampling.

## 10. Choosing among the classics

| Situation | Pick |
|---|---|
| Few arms, binary or bounded rewards, you want a default | Thompson sampling |
| You need determinism and reproducibility | UCB1 with a tuned $$c$$, or KL-UCB |
| Exploration must be capped at a known rate for safety | Epsilon-greedy with a small $$\epsilon$$ |
| Reward model is a black box you cannot put a posterior on | Epsilon-greedy, or bootstrapped Thompson (part 2) |
| Rewards may be chosen adversarially | EXP3 |
| You want to find the best arm and then stop | Successive elimination, LUCB, or a plain A/B test |
| Arms have features and the best arm depends on the situation | A contextual bandit, see part 2 |

The last row is the one that matters in almost every real application. A single best arm for everyone is rare; the best price, headline or recommendation depends on who is asking. That is the subject of [part 2]({% post_url 2026-12-31-bandits-part-2-contextual %}).

## References

- Lattimore and Szepesvári, *Bandit Algorithms* (2020). The reference textbook, free online.
- Sutton and Barto, *Reinforcement Learning: An Introduction*, chapter 2. The gentlest introduction.
- Auer, Cesa-Bianchi and Fischer, *Finite-time analysis of the multiarmed bandit problem* (2002). UCB1 and EXP3.
- Chapelle and Li, *An empirical evaluation of Thompson sampling* (2011). The paper that made industry adopt it.
- Russo et al., *A tutorial on Thompson sampling* (2018).
