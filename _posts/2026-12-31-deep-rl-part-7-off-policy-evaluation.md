---
title: "Deep RL, part 7: off-policy evaluation, knowing a policy's value before you deploy it"
date: 2026-12-31 20:08:00 +0100
categories: [Machine Learning, Reinforcement Learning]
tags: [reinforcement-learning, off-policy-evaluation, offline-rl, importance-sampling, python]
description: "Off-policy evaluation from bandits to sequential problems: direct method, IPS, self-normalised IPS, doubly robust, their bias and variance measured on one dataset, then per-decision importance sampling and fitted Q evaluation on a CartPole log, with the horizon curse shown in numbers and FQE used to rank offline RL checkpoints."
math: true
---

Last post of the [deep RL series]({% post_url 2026-12-31-deep-rl-part-1-q-learning %}). [Part 6]({% post_url 2026-12-31-deep-rl-part-6-offline-rl %}) ended on an uncomfortable fact: offline RL produces policies whose quality you cannot read from any training curve. [Part 3 of the bandit series]({% post_url 2026-12-31-bandits-part-3-production %}) introduced the tools for the one-step case in a page. This post does the job properly: the estimators, their bias and variance measured side by side, and then the sequential case, where most of them stop working.

## 1. The question

You have a log $$\mathcal{D} = \{(x_i, a_i, r_i)\}$$ collected by a **behaviour** (or logging) policy $$\mu$$, and a **target** policy $$\pi$$ you are thinking of deploying. You want

$$
V(\pi) = \mathbb{E}_{x \sim p(x), \, a \sim \pi(\cdot \mid x)} \big[ r(x, a) \big]
$$

the average reward $$\pi$$ would collect, **without running it**. The difficulty is the same as in every post of this series: for each logged context, you observed the reward of one action, the one $$\mu$$ chose, and $$\pi$$ may have chosen another. Off-policy evaluation (OPE), also called counterfactual evaluation, is the set of methods for filling that hole with an estimate whose error you can characterise.

Everything in this post assumes you logged the **propensities** $$\mu(a_i \mid x_i)$$, the probability with which the behaviour policy chose what it chose. If your logs do not have them, section 2.1 is the only thing you can do, and you should start logging them today.

## 2. The bandit case: four estimators

### 2.1 Direct method (DM)

Fit a reward model $$\hat{r}(x, a)$$ on the log by supervised regression, then ask it about $$\pi$$:

$$
\hat{V}_\text{DM} = \frac{1}{n} \sum_{i} \sum_{a} \pi(a \mid x_i) \, \hat{r}(x_i, a)
$$

Low variance, because it averages a smooth function rather than noisy rewards. **Biased** whenever the model is wrong, and the model is always wrong exactly where it matters: on the actions $$\mu$$ rarely took, where there is little data to fit. DM is the only estimator available without propensities, which makes it the most used and the least trustworthy.

### 2.2 Inverse propensity scoring (IPS)

Reweight each logged reward by how much more likely $$\pi$$ was to take the logged action than $$\mu$$ was:

$$
\hat{V}_\text{IPS} = \frac{1}{n} \sum_{i} w_i \, r_i, \qquad w_i = \frac{\pi(a_i \mid x_i)}{\mu(a_i \mid x_i)}
$$

**Unbiased** for any $$\pi$$ whose actions $$\mu$$ could have taken ($$\mu(a \mid x) > 0$$ wherever $$\pi(a \mid x) > 0$$). The proof is one line: $$\mathbb{E}_\mu[w \, r] = \sum_a \mu(a \mid x) \frac{\pi(a \mid x)}{\mu(a \mid x)} r(x, a) = \sum_a \pi(a \mid x) r(x, a)$$. The cost is variance: a logged action with $$\mu = 0.01$$ that $$\pi$$ likes gets weight 100, and a handful of such rows dominate the average. **Clipping** the weights at some $$M$$ removes the variance and introduces bias, in proportion to how much weight was clipped.

### 2.3 Self-normalised IPS (SNIPS)

Divide by the sum of weights instead of $$n$$:

$$
\hat{V}_\text{SNIPS} = \frac{\sum_i w_i r_i}{\sum_i w_i}
$$

The weights sum to $$n$$ in expectation, so this is consistent, with a small bias that vanishes as $$n$$ grows and a variance that is often much smaller than IPS, because a batch with unusually large weights no longer inflates the numerator without inflating the denominator. It also has a useful invariance: adding a constant to all rewards shifts the estimate by that constant, which IPS does not guarantee.

### 2.4 Doubly robust (DR)

Use the model as a baseline and correct it with IPS on the residual:

$$
\hat{V}_\text{DR} = \frac{1}{n} \sum_{i} \Big[ \underbrace{\sum_a \pi(a \mid x_i) \hat{r}(x_i, a)}_{\text{DM term}} + \underbrace{w_i \big( r_i - \hat{r}(x_i, a_i) \big)}_{\text{IPS on the residual}} \Big]
$$

If the model is right, the residuals are noise around zero and the IPS term adds little variance. If the propensities are right, the IPS term corrects whatever bias the model has. The estimator is unbiased if **either** is correct, hence the name (Dudík, Langford and Li 2011). It is the default in every serious OPE library.

### 2.5 The effective sample size

Before reading any estimate, compute

$$
n_\text{eff} = \frac{\left( \sum_i w_i \right)^2}{\sum_i w_i^2}
$$

It is the number of uniformly weighted samples that would carry the same information. If $$n_\text{eff}$$ is 30 out of 1,000 rows, every IPS-family estimate is effectively based on 30 observations, whatever its printed confidence interval says.

### 2.6 The code

```python
def estimators(X, A, R, p_log, pi_target, r_hat_fn, clip=10.0):
    """pi_target: (n, K) probabilities of the policy under evaluation.
    r_hat_fn: a reward model fitted on the log, returns (n, K) predictions."""
    n = len(A); idx = np.arange(n)
    w = pi_target[idx, A] / p_log                             # importance weight of the logged action
    r_hat = r_hat_fn(X)
    dm = (pi_target * r_hat).sum(1)                           # per-row direct-method value
    out = {
        "DM": dm.mean(),
        "IPS": (w * R).mean(),
        "IPS clip 10": (np.minimum(w, clip) * R).mean(),
        "SNIPS": (w * R).sum() / w.sum(),
        "DR": (dm + w * (R - r_hat[idx, A])).mean(),
    }
    return out, w.sum() ** 2 / (w ** 2).sum()                 # estimates, effective sample size
```

**The lines that matter.**

- `w = pi_target[idx, A] / p_log`: the weight is the target's probability of the **logged** action divided by the logged propensity. For a deterministic target, `pi_target[idx, A]` is 0 or 1, so every row where the policies disagree is simply dropped.
- `(pi_target * r_hat).sum(1)` evaluates the model under the **target** policy's action distribution. This is where DM can ask the model about actions it has never seen data for.
- `w * (R - r_hat[idx, A])` is the DR correction: the importance-weighted **residual** at the logged action, not the importance-weighted reward. If `r_hat` were perfect this term would be zero-mean noise.
- `np.minimum(w, clip)` is the only line that deliberately introduces bias.

### 2.7 Measured bias and variance

A synthetic contextual bandit with 5 arms, 10 features and reward noise 0.3, where the true value of any policy can be computed exactly. The target policy is near-greedy on the true expected rewards. The reward model is a ridge regression per arm using only **5 of the 10 features**, which makes it misspecified, as real models are. 1,000 logged rows, 300 repetitions, so the bias and standard deviation of each estimator are measured rather than guessed.

**Uniform logger.** Every arm logged with probability 0.2.

| Estimator | Mean | Bias | Std | RMSE |
|---|---|---|---|---|
| True value | 0.319 | | | |
| DM | 0.136 | -0.183 | 0.010 | 0.183 |
| IPS | 0.318 | -0.002 | 0.029 | 0.029 |
| IPS, clip 10 | 0.318 | -0.002 | 0.029 | 0.029 |
| SNIPS | 0.319 | -0.001 | 0.022 | 0.022 |
| DR | 0.316 | -0.004 | 0.024 | 0.025 |

The effective sample size is 304 of 1,000 (the target concentrates on one arm per context, the logger spreads over five). DM is **precise and wrong**: a standard deviation of 0.01 around an answer that is off by 0.18, which is 57 percent of the true value. This is what a misspecified model does, and nothing in DM's own output reveals it. The three propensity-based estimators are all unbiased; SNIPS has the lowest variance. Clipping at 10 does nothing because no weight exceeds 5.

**Skewed logger.** The logger prefers the arms the target dislikes, so the actions the target wants were rarely logged.

| Estimator | Mean | Bias | Std | RMSE |
|---|---|---|---|---|
| True value | 0.320 | | | |
| DM | 0.165 | -0.155 | 0.011 | 0.155 |
| IPS | 0.320 | +0.000 | 0.112 | 0.112 |
| IPS, clip 10 | 0.122 | -0.197 | 0.024 | 0.199 |
| SNIPS | 0.313 | -0.007 | 0.071 | 0.072 |
| DR | 0.319 | -0.001 | 0.084 | 0.084 |

The effective sample size is now **32 of 1,000**, and the largest weight averages 113. IPS is still unbiased but its standard deviation quadrupled to a third of the true value: one row in thirty carries the estimate. Clipping at 10 kills the variance and creates a bias as large as DM's, because the clipped rows were exactly the informative ones. SNIPS and DR both keep the bias near zero and cut the variance by a quarter to a third relative to IPS. DR does not beat SNIPS here because the model it leans on is misspecified; with a better model it would.

The general lessons, which hold on real data:

1. **Report $$n_\text{eff}$$ with every estimate.** The second table is not a 1,000-row evaluation.
2. **Never trust DM alone.** Use it as one input to DR.
3. **Clipping is not free.** If you clip, report the fraction of total weight that was clipped and treat the estimate as a lower bound.
4. **SNIPS or DR by default.** They are the estimators behind most production counterfactual-evaluation systems.
5. **Variance comes from the mismatch between $$\pi$$ and $$\mu$$.** The best remedy is upstream: log with a policy that explores a little everywhere, so that no future candidate is unevaluable.

## 3. The sequential case

In an RL problem the policy acts for $$T$$ steps and the return is a sum. The weight of a whole trajectory is the **product** of the per-step ratios:

$$
w_{1:T} = \prod_{t=1}^{T} \frac{\pi(a_t \mid s_t)}{\mu(a_t \mid s_t)}
$$

and trajectory-level IPS averages $$w_{1:T} \, G$$ over logged episodes. **Per-decision importance sampling** (Precup, Sutton and Singh 2000) improves this by weighting each reward only by the ratios up to its own step, since later actions cannot have caused earlier rewards:

$$
\hat{V}_\text{PDIS} = \frac{1}{n} \sum_{i} \sum_{t=1}^{T} \gamma^{t-1} \, w^{(i)}_{1:t} \, r^{(i)}_t
$$

### 3.1 A worked weight

Three steps, per-step ratios $$(1.4, 0.8, 1.4)$$: the target is 40 percent more likely than the logger to take the first action, 20 percent less likely for the second, 40 percent more for the third. Cumulative weights: $$1.4, \; 1.12, \; 1.568$$. The first reward is weighted 1.4, the second 1.12, the third 1.57. Modest.

Now a horizon of 100 with a ratio of 1.1 at every step: $$1.1^{100} = 13{,}781$$. Or ratios alternating 1.4 and 0.8, which average to 1.1 arithmetically but whose product is $$(1.12)^{50} = 289$$. A policy that is only slightly different from the logger at each step is astronomically different over a trajectory, and the trajectory weights range over many orders of magnitude. A **deterministic** target policy makes it worse: its ratio at each step is either $$1 / \mu(a_t \mid s_t)$$ or exactly zero, and one disagreement anywhere zeroes the whole trajectory.

### 3.2 Measured on the CartPole log

The dataset from part 6: 437 episodes, 50,000 transitions, behaviour policy $$\epsilon$$-greedy with $$\epsilon = 0.3$$ around a mediocre DQN, propensities recorded. Three deterministic target policies from part 6 and, as a sanity check, the behaviour policy itself, for which every ratio is exactly 1. The ground truth is the discounted return ($$\gamma = 0.99$$) measured by actually running each policy for 100 episodes, which is the thing OPE is supposed to predict without doing.

```python
def per_decision_is(policy, horizon):
    """Truncated per-decision importance sampling over the first `horizon` steps of each logged episode."""
    pi = pi_probs(policy, S)[np.arange(len(A)), A]
    rho = pi / P                                              # per-step ratio pi(a|s) / mu(a|s)
    ests, nonzero = [], 0
    for st, en in zip(starts, ends):
        idx = np.arange(st, min(en, st + horizon))
        w = np.cumprod(rho[idx])                              # cumulative weight up to each step
        g = (GAMMA ** np.arange(len(idx)) * w * R[idx]).sum()
        ests.append(g); nonzero += w[-1] > 0
    return float(np.mean(ests)), nonzero / len(starts)
```

`np.cumprod(rho[idx])` is the whole method: the running product of ratios along the episode. `nonzero` counts the episodes whose weight survived to the end of the horizon.

**Sanity check, target = behaviour.** All ratios are 1, so the estimate is just the average truncated return of the log.

| Horizon | PDIS estimate | Truth | Episodes with non-zero weight |
|---|---|---|---|
| 5 | 4.90 | 4.90 | 100% |
| 20 | 17.43 | 17.57 | 100% |
| 50 | 33.41 | 32.36 | 100% |
| 200 | 59.41 | 55.72 | 100% |

Correct to within Monte Carlo noise. The machinery works.

**Target = the CQL policy from part 6** (true discounted value 95.5, against 60.9 for the behaviour policy):

| Horizon | PDIS estimate | Truth | Episodes with non-zero weight |
|---|---|---|---|
| 5 | 3.87 | 4.90 | 9.4% |
| 10 | 6.22 | 9.56 | 0.7% |
| 20 | 7.45 | 18.21 | 0.0% |
| 200 | 7.45 | 86.54 | 0.0% |

At horizon 5, nine percent of the logged episodes agree with the deterministic target on all five actions, and those few carry the estimate. By horizon 20, **no** episode agrees for the full span, every weight is zero, and the estimator returns the frozen sum of whatever it had accumulated. It reports a value of 7.45 for a policy worth 86.5. The IQL policies behave identically: 0.7 percent of episodes survive five steps, none survive ten.

This is the **horizon curse**, and it is not a flaw of the implementation. The behaviour policy agrees with a given deterministic target on a given step with probability about 0.85 at best (it plays the target's action when greedy coincides, with probability $$1 - \epsilon/2$$). Over 20 steps that is $$0.85^{20} = 4$$ percent of episodes in the best case, and in practice fewer. Importance sampling is a method for horizons of a few steps, or for target policies that stay very close to the logger. For a 200-step control problem it is useless, and no amount of clipping or self-normalisation changes that: there is no information to normalise.

### 3.3 Fitted Q evaluation

The alternative is the model-based route: learn the target policy's own value function from the log. **Fitted Q evaluation** (Le, Voloshin and Yue 2019) is the Q-learning of part 2 with one change: the bootstrap uses the **target policy's** action, not the max.

$$
Q_\pi(s, a) \leftarrow r + \gamma \, \mathbb{E}_{a' \sim \pi(\cdot \mid s')} \big[ Q_\pi(s', a') \big]
$$

Iterated to convergence, this is a regression with a moving target, evaluated at the actions $$\pi$$ would take. The value estimate is $$\hat{V}_\text{FQE} = \frac{1}{n_0} \sum_{\text{start states}} \sum_a \pi(a \mid s_0) Q_\pi(s_0, a)$$.

```python
def fqe(policy, steps=40_000, batch=256, lr=1e-4, target_every=250, q_max=1 / (1 - GAMMA), seed=0):
    """Fitted Q evaluation: regress Q_pi(s,a) <- r + gamma * Q_pi(s', pi(s')) on the logged data, no max anywhere."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    q = QNet(4, 2); q_t = copy.deepcopy(q); opt = torch.optim.Adam(q.parameters(), lr=lr)
    pi_next = torch.as_tensor(pi_probs(policy, S2))           # (n, 2), fixed: the policy does not change
    for step in range(steps):
        idx = rng.integers(0, len(A), batch)
        s, a, r, s2, d = (torch.as_tensor(x[idx]) for x in (S, A, R, S2, D))
        with torch.no_grad():
            v_next = (q_t(s2) * pi_next[idx]).sum(1).clamp(0.0, q_max)   # E_{a' ~ pi}[Q(s', a')], kept in the feasible range
            y = r + GAMMA * (1 - d) * v_next
        loss = F.mse_loss(q(s).gather(1, a.unsqueeze(1)).squeeze(1), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % target_every == 0:
            q_t.load_state_dict(q.state_dict())
    with torch.no_grad():
        s0 = torch.as_tensor(S[starts]); p0 = torch.as_tensor(pi_probs(policy, S[starts]))
        return float((q(s0) * p0).sum(1).mean())               # value of the start-state distribution
```

**The lines that matter.**

- `pi_next` is computed **once**, before the loop. The policy under evaluation is fixed; only $$Q_\pi$$ is learned. This is what makes FQE a regression problem rather than a control problem, and far more stable than offline Q-learning.
- `(q_t(s2) * pi_next[idx]).sum(1)` is the expectation of $$Q$$ under the target policy at the next state. For a deterministic target it just picks the target's action. There is no `max`, so FQE does not suffer the optimisation bias of part 6's offline DQN. It does still evaluate $$Q$$ at actions the log may not cover well, which is why it is biased when $$\pi$$ is far from $$\mu$$.
- `.clamp(0.0, q_max)` enforces the known range of values: rewards are in $$[0, 1]$$, so no value can exceed $$1/(1-\gamma) = 100$$. Without this, the first attempt at FQE on the CQL policy diverged to a value of $$-102$$, which is impossible, and the IQL policy was estimated at 121, also impossible. Domain knowledge about the reward scale is the cheapest regulariser there is.
- `target_every=250` with a hard copy, and a learning rate of $$10^{-4}$$, replaced a soft update that had been too slow for the values to converge within the step budget. In an earlier run, 8,000 steps with a soft target reached only a third of the true value for the behaviour policy. FQE must be run to convergence, and convergence takes roughly horizon-many target refreshes.
- The return value averages over the **start states** of the logged episodes, weighted by the target's action probabilities there. That is the quantity a deployment would experience.

### 3.4 FQE on the same policies

| Target policy | True value | FQE estimate | Error |
|---|---|---|---|
| Behaviour policy | 60.94 | 60.78 | -0.3% |
| CQL, $$\alpha = 1$$, final | 95.47 | 78.28 | -18% |
| IQL, $$\beta = 3$$, final | 80.16 | 65.69 | -18% |
| IQL, $$\beta = 1$$, 6,000 steps | 97.47 | 80.83 | -17% |
| IQL, $$\beta = 1$$, 9,000 steps | 98.12 | 87.52 | -11% |
| IQL, $$\beta = 1$$, 15,000 steps | 95.23 | 92.59 | -3% |
| IQL, $$\beta = 1$$, 30,000 steps | 92.77 | 81.61 | -12% |

Three readings.

**FQE answers the question importance sampling could not.** Every learned policy is estimated well above the behaviour policy's 61, and every one of them is in fact better. Where PDIS returned 7 for a policy worth 95, FQE returns 78. For the sanity-check policy, where no distribution shift exists, it is accurate to a fraction of a percent.

**FQE is biased toward the data.** Every learned policy is underestimated by 10 to 18 percent, and in the same direction. The learned policies hold the pole up for hundreds of steps and visit states the mediocre logger rarely reached; $$Q_\pi$$ at those states is extrapolated from a few examples and shrinks toward the clamp and toward the data's values. This is the sequential version of DM's bias, and it does not show up in any loss curve.

**Ranking is harder than valuing.** The true values of the four IQL checkpoints span 92.8 to 98.1, a 5 percent range, while FQE's errors are 3 to 17 percent. FQE puts the 15,000-step checkpoint first, the truth puts it third. It does get the behaviour policy last and all learned policies above it, which is the decision that matters most, but it cannot reliably pick the best of several good candidates. Two caveats make this less bad than it looks. The discounted ground truth compresses differences: with $$\gamma = 0.99$$ a policy that survives 250 steps and one that survives 450 both score near 95, so the "true" ranking here is itself a coin flip. And a real deployment decision is a threshold ("is it better than what we have, by enough to justify the risk"), which FQE answers correctly for every row.

## 4. Putting it together

| Setting | Use | Avoid |
|---|---|---|
| One-step decisions, propensities logged | DR, with SNIPS as a cross-check; report $$n_\text{eff}$$ | DM alone; clipped IPS without reporting the clipped mass |
| One-step decisions, no propensities | DM, treated as a smoke test, then a live test | Any claim of an unbiased estimate |
| Short horizon (under 10 steps), stochastic target close to the logger | Per-decision IS, self-normalised; DR extensions (Jiang and Li 2016) | Trajectory-level IS |
| Long horizon or deterministic target | FQE, run to convergence, values clamped to the known range | Any importance-sampling estimator |
| Choosing among several offline RL checkpoints | FQE for the screening, plus the conservative Q values themselves as a tie-break, then a live A/B on the finalists | Picking the checkpoint with the lowest training loss or the highest unregularised Q |
| Final go or no-go | A live A/B test with the candidate as one arm, judged on the business metric | Any purely offline verdict |

The pipeline that production teams converge on is the same everywhere: **log propensities, estimate offline with DR or FQE, ship only candidates whose offline estimate clears the incumbent by a margin larger than the method's known bias, and confirm live**. OPE does not replace the experiment. It decides which experiments are worth running, and it is the only tool that can rule out a bad policy before a single user sees it.

## 5. Who uses off-policy evaluation in production

| Organisation | Use |
|---|---|
| Netflix | Replay and IPS-family evaluation of artwork and recommendation policies before A/B tests; one of the earliest public accounts of the practice |
| Microsoft | The Decision Service and Azure Personalizer logged propensities on every decision and evaluated candidate policies offline with IPS and DR (Agarwal et al. 2016) |
| Meta | Horizon / ReAgent's counterfactual policy evaluation module gates every offline-trained agent before deployment, with sequential DR and weighted IS estimators |
| Spotify, Criteo, Amazon advertising | Counterfactual evaluation of ranking and bidding policies from logged auctions; Criteo released one of the main public datasets for the problem |
| Open Bandit Pipeline (ZOZO) | An open-source library and dataset that made comparing OPE estimators on real logs routine |
| Healthcare and education research | FQE and importance-sampling estimators to evaluate treatment and tutoring policies from records, where live experimentation is constrained |

The practice is most mature in recommendation and advertising, where decisions are nearly one-step and propensities are cheap to log. It is least mature exactly where the stakes are highest, in long-horizon physical and clinical problems, because that is where the horizon curse lives and FQE's bias is hardest to bound. If this series has one practical conclusion, it is that the single most valuable line of code in an RL system is the one that writes $$\mu(a \mid s)$$ to the log.

## References

- Dudík, Langford and Li, *Doubly robust policy evaluation and learning* (2011).
- Swaminathan and Joachims, *The self-normalized estimator for counterfactual learning* (2015).
- Precup, Sutton and Singh, *Eligibility traces for off-policy policy evaluation* (2000). Per-decision importance sampling.
- Jiang and Li, *Doubly robust off-policy value evaluation for reinforcement learning* (2016).
- Thomas and Brunskill, *Data-efficient off-policy policy evaluation for reinforcement learning* (2016).
- Le, Voloshin and Yue, *Batch policy learning under constraints* (2019). Fitted Q evaluation as used here.
- Voloshin, Le, Jiang and Yue, *Empirical study of off-policy policy evaluation for reinforcement learning* (2021). The benchmark that compares all of the above.
- Agarwal et al., *Making contextual decisions with low technical debt* (2016). The Microsoft Decision Service.
- Saito et al., *Open Bandit Dataset and Pipeline* (2021).
