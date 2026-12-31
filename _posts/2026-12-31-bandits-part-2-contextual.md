---
title: "Bandits, part 2: contextual bandits, from LinUCB to neural networks"
date: 2026-12-31 16:30:00 +0100
categories: [Machine Learning, Reinforcement Learning]
tags: [bandits, reinforcement-learning, linucb, thompson-sampling, python]
description: "Contextual bandits explained line by line: LinUCB (disjoint and hybrid), linear Thompson sampling, the two knobs alpha and lambda, warm starts, and what to do when the reward is not linear. Tested NumPy code and a synthetic regret benchmark."
math: true
---

Second post of the bandit series. [Part 1]({% post_url 2026-12-31-bandits-part-1-classic-algorithms %}) covered bandits where every round is the same. This part adds the one ingredient that makes bandits useful in practice: **context**. [Part 3]({% post_url 2026-12-31-bandits-part-3-production %}) covers what happens when you deploy one.

## 1. Why context

A single "best arm for everyone" is rare. The best discount depends on the customer, the best headline on the reader, the best delivery fee on the distance and the hour. A classic bandit averages over all of that and converges to the arm that is best **on average**, which can be worse than any personalised rule.

A **contextual bandit** observes a feature vector $$x_t \in \mathbb{R}^d$$ before choosing. The protocol becomes:

1. observe the context $$x_t$$ (and possibly the set of arms allowed in this situation),
2. choose an arm $$a_t$$,
3. observe the reward $$r_t$$ of that arm only.

The goal is still to minimise regret, but regret is now measured against the best **policy** $$\pi^*(x)$$, a function from context to arm, rather than against the best fixed arm:

$$
R_T = \sum_{t=1}^{T} \left( \mathbb{E}[r \mid x_t, \pi^*(x_t)] - \mathbb{E}[r \mid x_t, a_t] \right)
$$

Contextual bandits are a supervised learning problem with a hole in it. You would love to fit a model $$f(x, a) \approx \mathbb{E}[r \mid x, a]$$ by regression, but you only have labels for the arms you played, and which arms you played depends on the model you had at the time. Every contextual bandit algorithm is a regression model plus a rule for handling that hole.

### A running example

Suppose a platform sets a fee for a delivery when it is created. A rule-based system proposes a base fee. The bandit's job is to **adjust** it: a few arms such as "lower by 0.30", "keep", "raise by 0.50", "raise by 1.00". The context is what we know about the delivery at that moment: distance, basket size, time slot, day of week, how busy the area is, how many couriers are nearby. The reward arrives hours later: say, the margin on the delivery if a courier took it, minus a penalty if nobody did and it had to be rescued by a human.

One decision per delivery, no sequence, a delayed scalar reward, a context, a handful of arms, and some arms forbidden in some situations (a fee can never go below a legal floor). This is a textbook contextual bandit, and it is the kind of problem where a bandit beats both a static rule and a full RL agent.

## 2. LinUCB

### 2.1 The idea

For each arm, LinUCB fits a **linear regression** from context to reward. When it must choose, it does not take the arm with the highest prediction. It adds to each prediction an **uncertainty bonus**, large when the arm has rarely been played on contexts like this one, and picks the highest total. An arm we know little about gets tried "just in case" until we know; an arm we know well is only chosen if it is actually good. This is optimism in the face of uncertainty, the same principle as UCB1, now with a confidence interval around a regression line instead of around a mean.

### 2.2 The model

Notation: $$d$$ is the context dimension, $$\mathcal{A}$$ the set of arms, $$x_t$$ the context at round $$t$$, $$a_t$$ the arm played, $$r_t$$ the reward.

LinUCB assumes that for each arm $$a$$ the expected reward is linear in the context:

$$
\mathbb{E}[r_t \mid x_t, a_t = a] = x_t^\top \theta_a^*, \qquad \theta_a^* \in \mathbb{R}^d \text{ unknown}
$$

Each arm has **its own** weight vector. This is the **disjoint** variant (Li et al. 2010). The weight on "distance" may be different for "lower by 0.30" and for "raise by 0.50", which is what we want: the effect of a price change depends on the situation.

### 2.3 The estimate: one ridge regression per arm

For arm $$a$$, played $$n_a$$ times on contexts $$x_1, \dots, x_{n_a}$$ with rewards $$r_1, \dots, r_{n_a}$$, estimate $$\theta_a$$ by regularised least squares:

$$
\hat{\theta}_a = \arg\min_\theta \sum_{i=1}^{n_a} (r_i - x_i^\top \theta)^2 + \lambda \|\theta\|^2
$$

The solution is closed-form. Define

$$
A_a = \lambda I_d + \sum_{i=1}^{n_a} x_i x_i^\top \quad (d \times d), \qquad
b_a = \sum_{i=1}^{n_a} r_i \, x_i \quad (d \times 1)
$$

then

$$
\hat{\theta}_a = A_a^{-1} b_a
$$

Mind the order of the factors. $$x^\top x$$ is a **number** (the squared norm). $$x x^\top$$ is a $$d \times d$$ **matrix** whose entry $$(j, l)$$ is $$x_j x_l$$; in NumPy it is `np.outer(x, x)`. That matrix is what gets added to $$\lambda I_d$$. On the diagonal of $$A_a$$ accumulates the sum of squares of each feature over the rounds where arm $$a$$ was played; off the diagonal, how the features vary together.

$$A_a$$ and $$b_a$$ are **sums**. Adding an observation means adding $$x x^\top$$ to $$A_a$$ and $$r \, x$$ to $$b_a$$. This is what makes the algorithm incremental and cheap, and it means the order of observations does not matter: after any sequence of updates, $$\hat{\theta}_a$$ is exactly the ridge regression on everything arm $$a$$ has seen.

### 2.4 The optimistic score

For a context $$x$$, LinUCB computes for each arm

$$
p_a(x) = \underbrace{x^\top \hat{\theta}_a}_{\text{prediction}} + \alpha \underbrace{\sqrt{x^\top A_a^{-1} x}}_{\text{bonus}}
$$

The bonus is the **width of the confidence interval** of the prediction at $$x$$. It is large when $$x$$ points in a direction where $$A_a$$ has accumulated few observations, in other words when arm $$a$$ has rarely been played on contexts resembling $$x$$. It shrinks toward zero as the arm is played on neighbouring contexts. For an arm never played, $$A_a = \lambda I$$ and the bonus is $$\|x\| / \sqrt{\lambda}$$.

### 2.5 The two knobs

**$$\lambda$$ (ridge): what you believe before any data.** It appears only at initialisation, $$A_a = \lambda I_d$$, and does two things.

- *Makes the maths possible.* Until an arm has seen at least $$d$$ linearly independent contexts, $$\sum x x^\top$$ is singular. $$\lambda I_d$$ adds a fake observation of weight $$\lambda$$ in every direction, so $$A_a$$ is invertible from the first round.
- *Pulls weights toward zero.* With a large $$\lambda$$ it takes many observations to move a weight away from 0; with a small one, a few noisy observations can swing it. It also sets the bonus of a never-played arm, $$\|x\| / \sqrt{\lambda}$$.

$$\lambda$$ only affects arms with little data. Once an arm has thousands of observations, $$\lambda I_d$$ is drowned in the sum.

**$$\alpha$$: how much you pay to learn.** It plays no role in the estimate, only in the choice. The bonus measures uncertainty; $$\alpha$$ says how much you value it.

- $$\alpha = 0$$: play the best prediction, period. A never-played arm predicts zero, a known good arm always beats it, the unknown is never tried. Greedy.
- $$\alpha$$ large: uncertainty dominates the prediction, poorly known arms are tried even when their prediction is bad.
- In between, $$\alpha$$ is the price you accept to pay today, in reward, to know tomorrow.

Theory gives $$\alpha = 1 + \sqrt{\ln(2/\delta)/2}$$ for a $$1 - \delta$$ confidence level, about 2.4 for $$\delta = 0.05$$. In practice that is too conservative for the same reason UCB1's constant was in part 1, and people start around 0.5 to 1 and tune on a simulation.

**How they interact.** $$\lambda$$ sets the size of the bonus at the start; $$\alpha$$ sets its weight in the decision; data makes the bonus shrink; $$\alpha$$ alone decides when exploration effectively stops. If the bandit explores too much at launch, lowering $$\alpha$$ reduces exploration everywhere and forever, raising $$\lambda$$ only reduces initial exploration and slows learning on new arms. Usually you keep $$\lambda = 1$$ and tune $$\alpha$$.

### 2.6 The algorithm step by step

Inputs: arms $$\mathcal{A}$$, dimension $$d$$, $$\alpha$$, $$\lambda$$.

**Initialise.** For each arm: $$A_a \leftarrow \lambda I_d$$, $$b_a \leftarrow 0_d$$.

**At each round $$t$$:**

1. Observe the context $$x_t$$ and the set of **allowed** arms $$\mathcal{A}_t \subseteq \mathcal{A}$$.
2. For each allowed arm: compute $$\hat{\theta}_a = A_a^{-1} b_a$$ and the score $$p_a = x_t^\top \hat{\theta}_a + \alpha \sqrt{x_t^\top A_a^{-1} x_t}$$.
3. Play $$a_t = \arg\max_{a \in \mathcal{A}_t} p_a$$, breaking ties at random.
4. Log $$(x_t, a_t)$$.
5. Later, when $$r_t$$ arrives, update **only the arm played**:
   $$A_{a_t} \leftarrow A_{a_t} + x_t x_t^\top, \qquad b_{a_t} \leftarrow b_{a_t} + r_t \, x_t$$

Arms not played do not change. **Where is the learning?** There is no training phase. What is learned are the sums $$A_a$$ and $$b_a$$; the weights $$\hat{\theta}_a$$ are not stored as a parameter that is nudged, they are **recomputed** from the sums whenever those change.


### 2.7 A worked example by hand

Two arms, $$d = 2$$, $$\lambda = 1$$, $$\alpha = 1$$. Both arms start at $$A_a = I_2$$, $$b_a = 0$$.

**Round 1.** Context $$x = (1, 3)^\top$$. Both arms have prediction 0 and bonus $$\|x\| / \sqrt{\lambda} = \sqrt{10} = 3.162$$; they tie, say arm 0 is played and the reward is $$r = 1$$. Update arm 0 only:

$$
x x^\top = \begin{pmatrix} 1 & 3 \\ 3 & 9 \end{pmatrix}, \qquad
A_0 = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix} + \begin{pmatrix} 1 & 3 \\ 3 & 9 \end{pmatrix} = \begin{pmatrix} 2 & 3 \\ 3 & 10 \end{pmatrix}, \qquad
b_0 = 1 \cdot (1, 3)^\top = (1, 3)^\top
$$

Invert (for a $$2 \times 2$$ matrix, swap the diagonal, negate the off-diagonal, divide by the determinant $$2 \cdot 10 - 3 \cdot 3 = 11$$):

$$
A_0^{-1} = \frac{1}{11} \begin{pmatrix} 10 & -3 \\ -3 & 2 \end{pmatrix} = \begin{pmatrix} 0.909 & -0.273 \\ -0.273 & 0.182 \end{pmatrix}, \qquad
\hat{\theta}_0 = A_0^{-1} b_0 = (0.091, 0.273)^\top
$$

Sanity check: $$x^\top \hat{\theta}_0 = 0.091 + 0.818 = 0.909$$, not 1. The ridge penalty pulled the fit toward zero, as it should with one observation.

**Round 2.** New context $$x' = (1, 1)^\top$$. Score both arms.

| Arm | Prediction $$x'^\top \hat{\theta}_a$$ | $$x'^\top A_a^{-1} x'$$ | Bonus | Score |
|---|---|---|---|---|
| 0 | $$0.091 + 0.273 = 0.364$$ | $$0.909 - 0.273 - 0.273 + 0.182 = 0.545$$ | $$\sqrt{0.545} = 0.739$$ | 1.102 |
| 1 | 0 | $$x'^\top I x' = 2$$ | $$\sqrt{2} = 1.414$$ | 1.414 |

Arm 1 wins **despite predicting zero**, because it has never been tried and its bonus is twice arm 0's. With $$\alpha = 0.3$$ the scores would be 0.585 against 0.424 and arm 0 would win: this is the whole meaning of $$\alpha$$ in two numbers.

**What an update does to the bonus.** Suppose instead arm 0 had been played on $$x'$$ and paid exactly what it predicted, 0.364. Then $$A_0$$ becomes $$\begin{pmatrix} 3 & 4 \\ 4 & 11 \end{pmatrix}$$ and $$b_0 = (1.364, 3.364)^\top$$. Recomputing, $$\hat{\theta}_0 = (0.091, 0.273)^\top$$ exactly as before, because the new observation was perfectly consistent with the current fit. But the bonus at $$x'$$ drops from 0.739 to $$\sqrt{6/17} = 0.594$$. Confirming evidence does not move the weights; it still shrinks the uncertainty. That is why LinUCB keeps exploring an arm less and less even when every observation agrees with it.

### 2.8 The code

```python
import numpy as np

class LinUCB:
    """Disjoint LinUCB (Li et al. 2010): one ridge regression per arm."""

    def __init__(self, n_arms, dim, alpha=1.0, lam=1.0):
        self.alpha = alpha
        self.A = np.array([lam * np.eye(dim) for _ in range(n_arms)])  # (K, d, d)
        self.b = np.zeros((n_arms, dim))                                # (K, d)

    def scores(self, x):
        A_inv = np.linalg.inv(self.A)                   # (K, d, d)
        theta = np.einsum("kij,kj->ki", A_inv, self.b)  # theta_k = A_k^-1 b_k
        pred = theta @ x                                # (K,)
        bonus = np.sqrt(np.einsum("i,kij,j->k", x, A_inv, x))
        return pred + self.alpha * bonus

    def select(self, x, allowed=None):
        p = self.scores(x)
        if allowed is not None:
            mask = np.full_like(p, -np.inf)
            mask[allowed] = 0.0
            p = p + mask
        return int(np.argmax(p))

    def update(self, x, k, reward):
        self.A[k] += np.outer(x, x)
        self.b[k] += reward * x
```

**The lines that matter.**

- `self.A = np.array([lam * np.eye(dim) ...])` is the initialisation $$A_a = \lambda I_d$$ for every arm, stacked into one array of shape (arms, d, d). All the state of the bandit is `self.A` and `self.b`. Save those two arrays and you have saved the model.
- `np.linalg.inv(self.A)` inverts all $$K$$ matrices at once. For $$d$$ up to a few hundred this costs microseconds. For larger $$d$$, or for very high request rates, cache `A_inv` per arm and refresh it with the **Sherman-Morrison** rank-one update after each observation, which is $$O(d^2)$$ instead of $$O(d^3)$$.
- `np.einsum("kij,kj->ki", A_inv, self.b)` is $$\hat{\theta}_a = A_a^{-1} b_a$$ for every arm in one call. Read the subscripts as "for each k, multiply matrix ij by vector j, giving vector i".
- `np.einsum("i,kij,j->k", x, A_inv, x)` is $$x^\top A_a^{-1} x$$ for every arm, the squared width of the confidence interval. Its square root is the bonus. This is the line that distinguishes LinUCB from plain regression.
- `pred + self.alpha * bonus` is the optimistic score. With `alpha=0` the class degrades to greedy ridge regression, which is a useful sanity check.
- The `allowed` mask adds $$-\infty$$ to forbidden arms before the argmax. This is how business constraints (a price floor, an out-of-stock item, a legal rule) enter the bandit without touching the model.
- `self.A[k] += np.outer(x, x)` and `self.b[k] += reward * x` are the entire update, and they touch only the arm that was played.

Two things the snippet leaves out on purpose, both of which matter in production: random tie-breaking in `select`, and doing the sums in float64 even if the contexts are stored in float32 (the sums grow large and float32 loses precision after a few hundred thousand updates).

### 2.9 Hybrid LinUCB: sharing weights across arms

The disjoint model treats "raise by 0.50" and "raise by 0.60" as unrelated. Nothing learned about one transfers to the other, so each new arm starts from zero. **Hybrid LinUCB** (same paper) adds a second feature vector $$z_{t,a}$$ that depends on both the context and the arm, with weights $$\beta^*$$ **shared** by all arms:

$$
\mathbb{E}[r_t \mid x_t, a] = z_{t,a}^\top \beta^* + x_t^\top \theta_a^*
$$

Typical $$z_{t,a}$$: the arm's numeric value (the amount of the price change) multiplied by a few context features, or the outer product of an arm embedding with the context. Information now flows between arms through $$\beta$$. The algorithm keeps the same shape, with an extra pair of shared sums $$(A_0, b_0)$$ and some cross terms in the confidence bound; the original paper spells it out in a dozen lines.

**Use the hybrid variant when** arms have a natural structure (ordered prices, products with attributes, articles with topics) and especially when new arms are added over time and should start from what their neighbours learned. **Stay disjoint when** arms are few and genuinely different, because the hybrid variant is harder to debug and its gains are small there.

## 3. Linear Thompson sampling

Same model, different exploration rule. Instead of adding a bonus to the prediction, **sample** a weight vector from the posterior and act greedily on the sample. For the ridge model the posterior of $$\theta_a$$ is Gaussian with mean $$\hat{\theta}_a$$ and covariance $$v^2 A_a^{-1}$$:

$$
\tilde{\theta}_a \sim \mathcal{N}\!\left( \hat{\theta}_a, \; v^2 A_a^{-1} \right), \qquad a_t = \arg\max_a x_t^\top \tilde{\theta}_a
$$

```python
class LinTS:
    """Linear Thompson sampling: same statistics, sample theta instead of a bonus."""

    def __init__(self, n_arms, dim, v=1.0, lam=1.0, seed=0):
        self.v = v
        self.A = np.array([lam * np.eye(dim) for _ in range(n_arms)])
        self.b = np.zeros((n_arms, dim))
        self.rng = np.random.default_rng(seed)

    def select(self, x):
        A_inv = np.linalg.inv(self.A)
        theta_hat = np.einsum("kij,kj->ki", A_inv, self.b)
        theta = np.array([
            self.rng.multivariate_normal(theta_hat[k], self.v**2 * A_inv[k])
            for k in range(len(self.b))
        ])
        return int(np.argmax(theta @ x))

    def update(self, x, k, reward):
        self.A[k] += np.outer(x, x)
        self.b[k] += reward * x
```

**The lines that matter.**

- `self.A`, `self.b` and `update` are **identical** to LinUCB. The two algorithms share their state. You can switch from one to the other in production without losing a single observation, which is a strong argument for logging $$(x, a, r)$$ rather than model weights.
- `self.rng.multivariate_normal(theta_hat[k], self.v**2 * A_inv[k])` is the posterior draw. The covariance $$A_a^{-1}$$ is the same matrix that gives LinUCB its bonus; LinUCB takes its worst case in the direction of $$x$$, LinTS samples from it.
- `np.argmax(theta @ x)` is greedy on the **sampled** weights, not the mean. That is all the exploration there is.


**Step by step.**

- *Initialise*: $$A_a = \lambda I_d$$, $$b_a = 0$$ for every arm (identical to LinUCB).
- *Each round*: for each arm compute $$\hat{\theta}_a = A_a^{-1} b_a$$, draw $$\tilde{\theta}_a \sim \mathcal{N}(\hat{\theta}_a, v^2 A_a^{-1})$$, score $$x^\top \tilde{\theta}_a$$. Play the arm with the highest score.
- *Update* (only the arm played): $$A_a \leftarrow A_a + x x^\top$$, $$b_a \leftarrow b_a + r \, x$$. Same as LinUCB.

**A small example.** Take the state at the end of the LinUCB example: arm 0 has $$\hat{\theta}_0 = (0.167, 0.333)^\top$$ with $$A_0 = \begin{pmatrix} 3 & 3 \\ 3 & 6 \end{pmatrix}$$, arm 1 is untouched with $$\hat{\theta}_1 = 0$$ and $$A_1 = I$$. Context $$x' = (1, 1)^\top$$, $$v = 0.5$$. Three independent rounds of sampling:

| Draw | $$\tilde{\theta}_0$$ | Score 0 | $$\tilde{\theta}_1$$ | Score 1 | Play |
|---|---|---|---|---|---|
| 1 | (0.104, 0.344) | 0.448 | (0.320, 0.052) | 0.373 | arm 0 |
| 2 | (0.413, 0.257) | 0.670 | (0.652, 0.474) | 1.126 | arm 1 |
| 3 | (0.328, -0.032) | 0.296 | (-0.312, 0.021) | -0.291 | arm 0 |

Arm 0's samples stay within about 0.2 of its mean score of 0.5, because two observations have already narrowed $$A_0^{-1}$$. Arm 1's samples swing from $$-0.29$$ to $$1.13$$ around a mean of 0, because its posterior is still the prior. Where LinUCB added a fixed bonus of 1.414 to arm 1 and chose it every time, LinTS chooses arm 1 only when its draw happens to be high, here one round in three. Both algorithms express the same uncertainty; LinUCB acts on its upper edge, LinTS acts on a random point inside it.

**Knob.** $$v$$ scales the posterior; $$v = 1$$ assumes unit reward noise. Agrawal and Goyal's analysis sets $$v$$ proportional to $$\sqrt{d \ln(T/\delta)}$$, which is far too wide in practice. The right value is close to the standard deviation of your reward noise. On the benchmark below, reward noise is 0.1:

| $$v$$ | Regret at 500 rounds | Regret at 3,000 rounds |
|---|---|---|
| 0.5 | 59.2 | 103.1 |
| 0.2 | 28.3 | 37.1 |
| 0.1 | 18.2 | 22.7 |
| 0.05 | 17.2 | 20.1 |

A factor of 10 on $$v$$ is a factor of 5 on regret. Same lesson as UCB1's constant: estimate your noise level and set the exploration scale to match.

**LinTS vs LinUCB.** LinTS handles **batches** better because its randomness spreads a batch of decisions across arms, where LinUCB would send the whole batch to one arm. LinUCB is **reproducible** and its bonus is a readable number you can plot and alert on. Empirically they end up close when both are tuned.

## 4. Beyond linear

The linear assumption is the main limit of both methods. Three ways around it, in increasing order of complexity.

**Feature engineering.** Put the non-linearities in $$x$$ by hand: interactions (distance times hour), bucketed variables, splines. Cheap, interpretable, and surprisingly far-reaching. This is what most deployed LinUCB systems do.

**Generalised linear bandits.** For binary rewards, a logistic model $$\mathbb{E}[r \mid x, a] = \sigma(x^\top \theta_a)$$ is better calibrated than a linear one. **UCB-GLM** and **Logistic Thompson sampling** (with a Laplace approximation of the posterior) keep the same structure. The price is that there is no closed-form estimate: each update runs a few Newton steps.

**Non-linear models with uncertainty.**

- **Neural-linear**: train a neural network on the logged data, use its last hidden layer as the context, and run LinUCB or LinTS on top. The network learns the representation, the linear bandit handles exploration. Robust and widely used (Riquelme et al. 2018 found it the most reliable of the deep bandit methods they benchmarked).
- **NeuralUCB / NeuralTS**: compute the confidence bound from the network's gradient features. Principled, expensive.
- **Bootstrapped Thompson sampling**: train an ensemble of models (gradient-boosted trees, networks) on bootstrap resamples of the data, pick one at random per decision, act greedily on it. Works with **any** model class and is the pragmatic choice when the reward model is already a tree ensemble you trust.
- **Epsilon-greedy around any model**: still the fallback. If you have a good supervised model and cannot get uncertainty out of it, random exploration at a small fixed rate is honest and simple.

**Policy-based contextual bandits.** Instead of modelling the reward, learn the policy directly by reducing the problem to cost-sensitive classification with inverse propensity weights. This is the approach of Vowpal Wabbit's `--cb` modes and of the "offset tree" and "epsilon-greedy with doubly robust" literature. Strong when the action set is large and the reward model is hopeless, which is the recommender-system regime.

## 5. A synthetic benchmark with known regret

You can never compute regret on real data. On a synthetic problem with known $$\theta_a^*$$ you can, and it is the first test any bandit implementation should pass.

```python
class LinearContextEnv:
    """Synthetic problem with known theta*, so regret is exact."""

    def __init__(self, n_arms, dim, noise=0.1, seed=0):
        self.rng = np.random.default_rng(seed)
        self.theta = self.rng.normal(size=(n_arms, dim)) / np.sqrt(dim)
        self.noise = noise
        self.dim = dim

    def context(self):
        x = self.rng.normal(size=self.dim)
        return x / np.linalg.norm(x)

    def reward(self, x, k):
        return float(self.theta[k] @ x + self.noise * self.rng.normal())

    def regret(self, x, k):
        means = self.theta @ x
        return float(means.max() - means[k])
```

Five arms, ten features, unit-norm contexts, reward noise 0.1, 3,000 rounds, averaged over 10 seeds:

| Agent | Regret at 500 rounds | Regret at 3,000 rounds |
|---|---|---|
| LinUCB, $$\alpha = 0$$ (greedy) | 17.1 | 20.2 |
| LinUCB, $$\alpha = 0.5$$ | 14.7 | 17.4 |
| LinUCB, $$\alpha = 2$$ | 23.8 | 30.9 |
| LinTS, $$v = 0.1$$ | 18.2 | 22.7 |
| LinTS, $$v = 0.5$$ | 59.2 | 103.1 |

Three observations.

1. **Every curve flattens.** Regret from round 500 to 3,000 grows by 3 to 7 units for the tuned agents, against 15 to 24 in the first 500 rounds. That is what learning looks like.
2. **Greedy is not a disaster here.** With $$\alpha = 0$$ LinUCB is only 15 percent worse than the best setting. That is because the contexts are random and diverse: every arm gets played on varied contexts simply because the predictions cross, so the data explores for free. Bastani, Bayati and Khosravi (2021) showed this formally: with enough **covariate diversity**, greedy is near-optimal. Do not count on it in production, where contexts are correlated and a greedy policy can lock an arm out of an entire segment, but do not be surprised when a small $$\alpha$$ wins.
3. **Over-exploration costs more than under-exploration** on a stationary problem. $$\alpha = 2$$ is worse than greedy. The theoretical constants are worst-case bounds, not recommendations.

## 6. Warm start from historical data

You usually have logs from the rule-based system that the bandit replaces. Because $$A_a$$ and $$b_a$$ are sums, you can **initialise** the bandit by running `update` over the history before the first live decision. The bandit then starts with the knowledge of the old policy instead of from zero.

Two traps.

- **Selection bias.** The old policy chose arms by a rule. If it only ever lowered the price on easy deliveries, the data for "lower" contains only easy deliveries, and the regression for that arm has never seen a hard one. The bandit will confidently extrapolate. Warm-start the arms the old policy used broadly, start the others cold, and keep $$\alpha > 0$$ so the extrapolation gets tested.
- **Reward centring.** If rewards have a large constant component (a margin of around 5 with variation of 1), the ridge penalty pulls the intercept toward zero and the bonus of a cold arm compares against a shifted scale. Subtract a baseline reward before updating, or add a constant feature and exclude it from the penalty.

A clean warm start is the difference between a bandit that is useful on day one and a bandit that spends a month rediscovering the obvious.

## 7. Summary: when to use a contextual bandit

| Pros | Cons |
|---|---|
| Personalised decisions with strong guarantees | Assumes one decision does not change the next situation |
| Needs far less data than full RL | Linear methods need feature engineering for non-linear effects |
| Learns online, adapts to new arms and segments | Exploration costs real reward and must be tuned |
| Interpretable: weights per arm, bonus per decision | Logging must record the context and the arm played, every time |
| Warm start from existing logs | Delayed rewards and drift need the extensions of part 3 |

**Reach for LinUCB or LinTS when** the decision is one shot, you have a handful to a few hundred arms, a context of tens to hundreds of features, and a scalar reward that arrives within a reasonable delay. Pricing adjustments, headline selection, ranking a short list, choosing a notification time, choosing a model variant per request.

**Reach for a non-linear bandit when** you already have a good supervised model of the reward and the linear one is clearly miscalibrated on important segments.

**Do not reach for a bandit when** today's action changes tomorrow's state: inventory, repeated interactions with the same user, anything with a budget that depletes over an episode. That is RL, or a bandit with constraints, which [part 3]({% post_url 2026-12-31-bandits-part-3-production %}) covers along with everything else that goes wrong between the notebook and production.

## References

- Li, Chu, Langford and Schapire, *A contextual-bandit approach to personalized news article recommendation* (2010). LinUCB, disjoint and hybrid.
- Agrawal and Goyal, *Thompson sampling for contextual bandits with linear payoffs* (2013).
- Chu, Li, Reyzin and Schapire, *Contextual bandits with linear payoff functions* (2011). The regret analysis.
- Riquelme, Tucker and Snoek, *Deep Bayesian bandits showdown* (2018). The neural-linear result.
- Bastani, Bayati and Khosravi, *Mostly exploration-free algorithms for contextual bandits* (2021).
- Lattimore and Szepesvári, *Bandit Algorithms*, chapters 19 to 24.
