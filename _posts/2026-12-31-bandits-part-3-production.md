---
title: "Bandits, part 3: from the notebook to production"
date: 2026-12-31 17:00:00 +0100
categories: [Machine Learning, Reinforcement Learning]
tags: [bandits, reinforcement-learning, off-policy-evaluation, mlops, python]
description: "Everything that goes wrong between a bandit notebook and a bandit in production: offline evaluation with replay and inverse propensity scoring, drift, delayed and batched rewards, business constraints, the other bandit families, monitoring, and a launch checklist. With tested code."
math: true
---

Last post of the bandit series. [Part 1]({% post_url 2026-12-31-bandits-part-1-classic-algorithms %}) covered the classic algorithms, [part 2]({% post_url 2026-12-31-bandits-part-2-contextual %}) the contextual ones. Both ran on simulations where the reward arrived instantly, the world never changed, and regret could be computed exactly. Production has none of those properties. This post is about the gap.

## 1. The production loop

A bandit in production is a loop with four steps and one log.

```
                 context x, allowed arms
   request  ──────────────────────────────►  bandit.select()
                                                   │
                        arm a, propensity p        ▼
   log (id, x, a, p, t) ◄────────────────── decision served
                                                   │
                        hours or days later        ▼
   log (id, r)          ◄────────────────── outcome observed
                                                   │
                                                   ▼
                                          bandit.update(x, a, r)
```

The log is the asset. The model state can be rebuilt from it in seconds, as we saw in part 2; the reverse is impossible. Every row must contain the context **as the bandit saw it**, the arm, the **propensity** (the probability with which the arm was chosen, see section 2), and a key to join the outcome later. Teams that log only the final decision and not the features that produced it have thrown away their ability to evaluate anything offline.

## 2. Offline evaluation

You cannot compute regret on real data because you never observe the reward of the arms you did not play. You can still estimate how a new policy **would have** performed on logged data, under conditions. This is **off-policy evaluation**, and it is what you do before any live test.

### 2.1 Replay

The replay method (Li, Chu, Langford and Wang 2011) is the simplest. Walk through the log. At each row, ask the candidate policy what it would do. If it agrees with the logged action, count the logged reward and let the policy update; if not, skip the row.

```python
def replay_evaluate(policy_factory, logged, n_arms, dim):
    """Li et al. 2011: keep only the logged rounds where the policy agrees
    with the logged (uniformly random) action. Unbiased for uniform logging."""
    policy = policy_factory(n_arms, dim)
    total, matched = 0.0, 0
    for x, k_logged, r in logged:
        if policy.select(x) == k_logged:
            policy.update(x, k_logged, r)
            total += r
            matched += 1
    return total / max(matched, 1), matched
```

**The lines that matter.**

- `if policy.select(x) == k_logged` is the whole method. Only the rows where history happens to contain the action the policy wanted are kept.
- `policy.update(x, k_logged, r)` inside the match branch means the policy **learns during the replay**, exactly as it would live. This evaluates the learning algorithm, not a frozen model.
- `matched` is the effective sample size. With $$K$$ arms logged uniformly you keep about $$1/K$$ of the data. With 20,000 logged rows and 5 arms we matched about 4,000.


**A small example.** Six logged rows, two arms logged uniformly at random, and a candidate policy that is a fixed rule "play arm 1 when the first feature is positive":

| Row | Context $$x$$ | Logged arm | Reward | Candidate's arm | Match | Counted |
|---|---|---|---|---|---|---|
| 1 | (0.8, 0.1) | 1 | 1 | 1 | yes | 1 |
| 2 | (-0.5, 0.3) | 1 | 0 | 0 | no | skipped |
| 3 | (0.2, -0.9) | 0 | 0 | 1 | no | skipped |
| 4 | (-0.7, 0.4) | 0 | 1 | 0 | yes | 1 |
| 5 | (0.6, 0.6) | 1 | 0 | 1 | yes | 0 |
| 6 | (-0.1, 0.9) | 1 | 1 | 0 | no | skipped |

Three rows match; their rewards are 1, 1, 0; the replay estimate of the candidate's value is $$2/3$$. The logging policy itself averaged $$3/6 = 0.5$$ over the same rows. Three rows is of course nothing, and that is the honest shape of the method: with $$K$$ arms you keep roughly $$1/K$$ of your log, so a replay on a month of data evaluates the candidate on about a month divided by $$K$$.

Replay is **unbiased only if the logging policy was uniformly random**. If the logs come from a rule-based system that only ever discounted large baskets, the rows where a candidate "15 %" matches are all large baskets, and the estimate is wildly optimistic. On our synthetic benchmark with uniform logging, replay rated LinUCB at a mean reward of about 0.35 against 0.00 for the random logging policy, and the three values of $$\alpha$$ came out within 0.004 of each other. That last number is the honest finding: on 4,000 matched rows, offline replay **cannot distinguish** $$\alpha = 0$$ from $$\alpha = 2$$. It tells you the bandit beats random, not which bandit to ship.

### 2.2 Inverse propensity scoring

When the logging policy was not uniform but you **recorded its probabilities**, reweight each row by how much more (or less) likely the candidate was to pick the logged action than the logger was:

$$
\hat{V}_{\text{IPS}}(\pi) = \frac{1}{n} \sum_{i=1}^{n} \frac{\mathbf{1}[\pi(x_i) = a_i]}{p_i} \, r_i
$$

where $$p_i$$ is the logged propensity. This is the same trick EXP3 used in part 1: dividing by the probability of observing an action makes the estimate unbiased for all actions.

```python
def ips_value(policy_actions, logged_actions, logged_rewards, logging_probs, clip=10.0):
    """Inverse propensity scoring with clipping. Works for any logging policy
    whose action probabilities were recorded."""
    w = (policy_actions == logged_actions) / logging_probs
    w = np.minimum(w, clip)
    return float(np.mean(w * logged_rewards))
```

**The lines that matter.**

- `(policy_actions == logged_actions) / logging_probs`: rows where the policies disagree get weight 0, rows where they agree get weight $$1/p_i$$. A row the logger almost never produced but the candidate wants counts for a lot.
- `np.minimum(w, clip)` is the practical compromise. A propensity of 0.001 gives a weight of 1,000 on one row, and the variance of the estimate explodes. Clipping introduces a small bias and removes most of the variance. Always report the clip level and the fraction of weight that was clipped.
- On the benchmark, IPS estimated the oracle greedy policy at 0.362 against a true value of 0.351. Close, with uniform logging and 20,000 rows. With a skewed logger and 2,000 rows it would not be.


**A small example.** Four logged rows, two arms, a logging policy that favoured arm 0 with probability 0.75 for some contexts and 0.5 for others, and a candidate policy to evaluate:

| Row | Logged arm | Propensity $$p$$ | Reward | Candidate's arm | Weight $$w$$ | $$w \cdot r$$ |
|---|---|---|---|---|---|---|
| 1 | 0 | 0.50 | 1 | 0 | $$1 / 0.5 = 2$$ | 2 |
| 2 | 1 | 0.25 | 0 | 1 | $$1 / 0.25 = 4$$ | 0 |
| 3 | 0 | 0.25 | 1 | 1 | 0 | 0 |
| 4 | 0 | 0.50 | 1 | 0 | $$1 / 0.5 = 2$$ | 2 |

IPS value: $$(2 + 0 + 0 + 2) / 4 = 1.0$$. That is **above the maximum possible reward of 1**, which cannot be right as an estimate of mean reward; it is the variance of IPS showing itself on four rows. Row 2 carries a weight of 4 because the logger rarely played arm 1 there, and row 3 contributes nothing because the policies disagree. The self-normalised version divides by the sum of weights instead of $$n$$: $$(2 + 0 + 0 + 2) / (2 + 4 + 0 + 2) = 0.5$$, a plausible number. The lesson generalises: plain IPS is unbiased but noisy, SNIPS trades a little bias for a lot less noise, and on any real dataset you report both with confidence intervals.

Three refinements you will need:

- **Self-normalised IPS (SNIPS)** divides by $$\sum w_i$$ instead of $$n$$. Lower variance, slight bias, almost always preferred.
- **Doubly robust (DR)** combines IPS with a reward model $$\hat{r}(x, a)$$: use the model's prediction for every arm, and correct it with IPS on the arm actually observed. Unbiased if **either** the propensities or the model are right. The standard estimator today (Dudík, Langford and Li 2011).
- **Direct method** uses only the reward model. Biased, low variance, and the only option when propensities were not logged. Treat it as a smoke test.

### 2.3 What offline evaluation can and cannot tell you

It **can** rank candidates that are close to the logging policy, catch bugs (a policy that scores below random is broken), and estimate the order of magnitude of a gain. It **cannot** reliably evaluate a policy that takes actions the logger almost never took, and it cannot see effects that the logged reward does not capture: cannibalisation, long-term user behaviour, customers learning to wait for the discount. For those you need a live experiment.

The live experiment design that works: **the bandit is one arm of an A/B test**. Control traffic gets the old rule, treatment traffic gets the bandit, and you compare on the business metric, not on the bandit's own reward. The bandit's internal regret curves are diagnostics; the A/B test is the verdict.

## 3. The world changes: non-stationarity

The ridge sums in LinUCB remember everything forever. If the relationship between context and reward drifts (season, a competitor's move, a change in the catalogue), the bandit keeps averaging the old world with the new and reacts slowly. Two standard fixes.

**Discounting.** Multiply the sums by $$\gamma < 1$$ before each update, so an observation from $$n$$ rounds ago weighs $$\gamma^n$$. The effective memory is about $$1 / (1 - \gamma)$$ rounds.

```python
class DiscountedLinUCB(LinUCB):
    """Forgetting factor gamma < 1: old observations fade, so the bandit
    tracks a drifting reward function."""

    def __init__(self, n_arms, dim, alpha=1.0, lam=1.0, gamma=0.99):
        super().__init__(n_arms, dim, alpha, lam)
        self.gamma = gamma
        self.lam = lam
        self.dim = dim

    def update(self, x, k, reward):
        self.A[k] = self.gamma * self.A[k] + (1 - self.gamma) * self.lam * np.eye(self.dim)
        self.b[k] = self.gamma * self.b[k]
        self.A[k] += np.outer(x, x)
        self.b[k] += reward * x
```

**The lines that matter.**

- `self.gamma * self.A[k]` shrinks the accumulated information, which **re-inflates the bonus**: an arm that was well known a month ago becomes uncertain again if it has not been played since. Forgetting and re-exploration are the same mechanism.
- `+ (1 - self.gamma) * self.lam * np.eye(self.dim)` keeps the ridge term at $$\lambda I$$ in steady state instead of letting it decay to zero, which would eventually make $$A_a$$ singular on an arm that is no longer played.
- Only the played arm is updated here, which means arms that are never played **never forget**. The discounted UCB literature discounts all arms every round; which one you want depends on whether you believe an unplayed arm's value drifts too. Usually it does.


**A small example.** Take $$A_0 = \begin{pmatrix} 3 & 3 \\ 3 & 6 \end{pmatrix}$$ from the LinUCB example in part 2 (two observations on top of $$\lambda = 1$$), and apply one discount step with $$\gamma = 0.9$$ before the next observation:

$$
A_0 \leftarrow 0.9 \begin{pmatrix} 3 & 3 \\ 3 & 6 \end{pmatrix} + 0.1 \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix} = \begin{pmatrix} 2.8 & 2.7 \\ 2.7 & 5.5 \end{pmatrix}
$$

The matrix shrank toward $$I$$, so $$A_0^{-1}$$ grew and the bonus $$\sqrt{x^\top A_0^{-1} x}$$ at any context went up. After about $$1 / (1 - 0.9) = 10$$ unplayed rounds the two old observations count for $$0.9^{10} \approx 0.35$$ of their original weight. The same $$\gamma$$ applied to $$b_0$$ shrinks the evidence about the **direction** of $$\theta_0$$ at the same rate, so the estimate stays consistent: less evidence, wider interval, more exploration.

On a synthetic test where the arms' true weights were swapped halfway through 6,000 rounds, plain LinUCB accumulated a regret of 691 against 234 for the discounted version with $$\gamma = 0.995$$, three times less. Before the swap they were identical.

**Sliding window.** Keep only the last $$W$$ observations per arm and rebuild the sums from them. Equivalent in spirit, with a hard memory instead of a soft one, and it needs the buffer of raw observations. Choose it when you want an interpretable "the model uses the last two weeks".

**Knob.** $$\gamma$$ or $$W$$ trades tracking speed against noise. Too much forgetting and the bandit chases noise; too little and it misses the drift. Set it from how fast the business actually changes, not from a grid search on a single month of data. A **change-point detector** that resets the sums on a detected shift is the alternative when drift is abrupt rather than gradual.

## 4. Rewards arrive late and in batches

In the simulations the reward came back before the next decision. In the discount example it comes back days later, and in the meantime the bandit has made thousands of other decisions with stale sums. Two consequences.

**You need a pending store.** The decision and the context must be kept until the outcome arrives.

```python
class DelayedFeedback:
    """Buffer decisions until their reward arrives, then update in a batch."""

    def __init__(self, agent):
        self.agent = agent
        self.pending = {}

    def act(self, decision_id, x, allowed=None):
        k = self.agent.select(x, allowed)
        self.pending[decision_id] = (x, k)
        return k

    def observe(self, decision_id, reward):
        x, k = self.pending.pop(decision_id)
        self.agent.update(x, k, reward)
```

Trivial code, non-trivial operations. In practice `pending` is a table in a database keyed by the business entity, the `observe` call is a batch job that runs when outcomes are known, and you must decide what to do with decisions whose outcome **never** arrives (a cancelled order, a lost event). Dropping them silently biases the data toward completed outcomes. Assign them an explicit reward, or at least count them.

**Batches reduce exploration diversity.** If 5,000 decisions are made between two updates, a deterministic algorithm like LinUCB will give all 5,000 identical contexts the same arm, and all 5,000 similar contexts nearly the same arm. The bonus does not shrink inside the batch, because no update has happened. Thompson sampling spreads the batch across arms in proportion to the posterior, which is why it is preferred in delayed-feedback settings. If you must use LinUCB with batches, either add a small random tie-breaking noise to the scores or shrink $$\alpha$$ to account for the fact that you are effectively exploring $$B$$ times per update rather than once.

A related trap: **the delay is informative**. Deliveries that get taken quickly report their reward quickly, failures report late. If you update on whatever has arrived, the recent data over-represents successes and the bandit becomes optimistic about everything it recently did. Either wait for a fixed horizon before updating, or model the delay explicitly.

## 5. Constraints and safety

Real decisions have rules the bandit must not break.

- **Allowed arms per context.** Already handled by the `allowed` mask in part 2. The bandit only explores within the feasible set. Log the allowed set too, or offline evaluation will count a forbidden arm as a disagreement.
- **Budget.** A total discount budget per day, an exploration budget per week. **Bandits with knapsacks** (Badanidiyuru, Kleinberg and Slivkins 2013) handle this formally; in practice a Lagrangian penalty on the reward or a hard cap on the share of exploratory arms is what ships.
- **Conservative exploration.** A guarantee that the bandit's cumulative reward stays within $$(1 - \epsilon)$$ of the baseline policy's at all times (Wu et al. 2016). The bandit plays the baseline whenever its confidence does not cover the loss. This is what a risk-averse stakeholder is actually asking for when they say "it must not be worse than today".
- **Exploration caps.** Even with Thompson sampling, cap the probability of any arm at a minimum (say 2 percent) so that propensities never get too small for IPS, and at a maximum so a single arm cannot take all traffic on a bad day.

## 6. The other bandit families

The series has focused on one arm per round with a scalar reward. Several common problems break that pattern, and each has its own family.

**Combinatorial and slate bandits.** You choose a **set** of arms at once: the five items on a shelf, the three stops of a route. The number of slates is combinatorial, so you cannot treat each slate as an arm. The standard trick is a **linear decomposition**: the slate's reward is a sum over items, you learn per-item values and pick the top slate under constraints. SlateQ at YouTube and the cascading bandits of Kveton et al. are the deployed examples.

**Cascading bandits.** A user scans a list top to bottom and clicks the first item they like. Feedback is "clicked position $$k$$", which tells you the items above were rejected and the ones below were not seen. A specialised reward model for rankings.

**Dueling bandits.** You cannot score an arm, only compare two: "which of these two layouts do you prefer", "which of these two LLM answers is better". The feedback is a preference, and the goal is to find the Condorcet winner. RUCB, Double Thompson sampling. This is the bandit formulation behind preference learning for language models.

**Best-arm identification.** You do not care about regret during the experiment, only about naming the right arm at the end, with a confidence guarantee. Clinical trials, choosing a model architecture, picking a supplier. **Successive halving** and **Hyperband** are best-arm identification applied to hyperparameter search.

**Many-armed and infinite-armed bandits.** When arms are continuous (a discount anywhere between 0 and 30 %) rather than a discrete set, discretise onto a grid and use a hybrid or kernel model so neighbouring values share information. **Gaussian process bandits** (GP-UCB) are the principled version and are the same thing as Bayesian optimisation.

**Bandits with side observations.** You sometimes see the reward of arms you did not play (a competitor's public price). Graph-structured feedback models exploit this.

## 7. Monitoring a live bandit

A bandit that is learning and a bandit that is broken look the same from the business metric for weeks. Watch the internals.

| Signal | What it tells you | Alert when |
|---|---|---|
| Share of traffic per arm, daily | Is the bandit converging, oscillating, or stuck | One arm above 95 percent, or share swings above 20 points day to day |
| Mean bonus (or posterior width) per arm | How much exploration is left | Bonus not decreasing on a played arm (feature scaling bug, or $$\gamma$$ too low) |
| Calibration per arm: mean prediction vs mean observed reward | Is the model right where it acts | Gap above the reward's noise level on any segment |
| Minimum propensity logged | Can the data still be evaluated offline | Below your exploration floor |
| Pending decisions age | Is feedback arriving | Median age above the expected delay |
| Reward per arm, with confidence intervals | The thing you actually care about | Overlapping intervals after the expected learning time (the arms may not differ) |
| Feature distribution drift | Is the context pipeline stable | Any feature's mean shifts by more than a few standard errors |

Plot calibration per **segment** (by region, by hour, by customer type), not just overall. A bandit that is well calibrated on average and badly calibrated on one segment is quietly making bad decisions there, and that is the segment that will complain.

## 8. Who runs bandits in production

Bandits are the most widely deployed form of RL. A short list from the [RL algorithms overview]({% post_url 2026-12-31-reinforcement-learning-algorithms-overview %}): Netflix personalises artwork with contextual bandits evaluated by replay; Spotify's home page and Microsoft's news headlines run on contextual bandits with IPS-based offline evaluation; Yahoo's front page was the original LinUCB deployment; Amazon, Booking, Zalando and most large marketplaces use bandits for ranking, pricing experiments and layout choices; and every major ad platform uses Thompson sampling somewhere in its auction stack. The pattern is always the same: short horizon, immediate or near-immediate reward, logged propensities, offline evaluation before online, and the bandit as one arm of an A/B test.

## 9. Launch checklist

Before the first live decision:

1. **Is it really a bandit?** Today's action does not change tomorrow's state. If it does, either accept the approximation knowingly or go to RL.
2. **Is the reward defined and observable** for every decision within a bounded delay, including the failures?
3. **Does the log capture context, arm, propensity, allowed set and a join key**, for every decision, before the response is sent?
4. **Did the implementation pass a synthetic test** with known regret, and does $$\alpha = 0$$ behave as greedy?
5. **Did offline evaluation (replay or DR) beat the current policy**, and do you know its confidence interval and clip rate?
6. **Is the warm start free of selection bias**, or have the biased arms been started cold?
7. **Are the exploration floor and ceiling set**, and the allowed-arm rules encoded outside the model?
8. **Is forgetting configured** with a memory length that matches how fast the business changes?
9. **Is the bandit an arm of an A/B test** judged on the business metric, with a kill switch to the old policy?
10. **Are the seven monitoring signals** of section 7 on a dashboard someone looks at?

If all ten are yes, ship it. Bandits are the part of reinforcement learning that reliably pays for itself, provided the engineering around them is taken as seriously as the algorithm.

## References

- Li, Chu, Langford and Wang, *Unbiased offline evaluation of contextual-bandit-based news article recommendation algorithms* (2011). The replay method.
- Dudík, Langford and Li, *Doubly robust policy evaluation and learning* (2011).
- Garivier and Moulines, *On upper-confidence bound policies for switching bandit problems* (2011). Discounted and sliding-window UCB.
- Joulani, György and Szepesvári, *Online learning under delayed feedback* (2013).
- Badanidiyuru, Kleinberg and Slivkins, *Bandits with knapsacks* (2013).
- Wu, Shariff, Lattimore and Szepesvári, *Conservative bandits* (2016).
- Agarwal et al., *Making contextual decisions with low technical debt* (2016). The Microsoft Decision Service paper, the best description of a production bandit loop.
- Bietti, Agarwal and Langford, *A contextual bandit bake-off* (2021).
