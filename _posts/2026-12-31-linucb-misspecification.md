---
title: "What happens to LinUCB when the reward is not linear: a problem with a known answer"
date: 2026-12-31 21:00:00 +0100
categories: [Machine Learning, Reinforcement Learning]
tags: [bandits, linucb, misspecification, feature-engineering, python]
description: "LinUCB assumes each arm's expected reward is linear in the context. This post builds a pricing problem whose optimal policy is known in closed form, runs LinUCB on three ground truths (linear, monotone-nonlinear, two-peak), and compares what it learns with the true solution. Raw features turn a contextual bandit into a fixed price and lose 15 % of revenue forever; the exploration bonus cannot save it; the right features recover 99.9 % of the oracle. With the mechanism, the theory, and a diagnostic that works on logged data alone."
math: true
---

[Part 2 of the bandit series]({% post_url 2026-12-31-bandits-part-2-contextual %}) introduced LinUCB and said, in one line, that "linear methods need feature engineering for non-linear effects". This post is that line taken seriously. What exactly breaks when the linear assumption is false? Does the confidence bound protect you? Does more exploration help? How bad can it get, and how would you know from production logs?

The method is the same as in the [reward design post]({% post_url 2026-12-31-reward-design %}): build a problem small enough that the true answer is known, run the algorithm, and compare. Here the true answer is an optimal fee for every hour of the day, computed exactly from the ground truth. LinUCB never sees the ground truth. We do.

## 1. The assumption

Disjoint LinUCB models the expected reward of arm $$a$$ in context $$x$$ as

$$
\mathbb{E}[r \mid x, a] = \theta_a^\top x .
$$

The regret bound of Chu et al. (2011), $$\tilde O(\sqrt{Td})$$, is proved under **realisability**: there exists a $$\theta_a^*$$ for which this equality holds exactly, for every $$x$$ the environment can produce. Everything the algorithm does follows from that belief:

- the ridge regression estimate $$\hat\theta_a = A_a^{-1} b_a$$ converges to $$\theta_a^*$$;
- the confidence width $$\alpha\sqrt{x^\top A_a^{-1} x}$$ measures how uncertain $$\hat\theta_a^\top x$$ is **because of noise and finite data**;
- the arm with the largest upper bound is played, so an arm is abandoned only when its upper bound is below another arm's lower estimate.

Misspecification means there is no $$\theta_a^*$$. The best the regression can do is the best linear approximation of a curve. The confidence width still shrinks with data, because it measures variance, not bias. So the algorithm can become certain and wrong at the same time. That is the hypothesis. The rest of the post tests it.

## 2. The problem and its known solution

A delivery platform must pick a **delivery fee** for each incoming order. The only context is the hour of the day, normalised to $$h \in [0, 1]$$ over an operating day from 08:00 to 23:00, so $$h = (\text{hour} - 8)/15$$: $$h = 0.33$$ is 13:00, $$h = 0.75$$ is 19:15. Four arms: fees of 3, 5, 7 and 9 euros. The customer accepts with probability $$p(f, h)$$ and the reward is the revenue $$f \cdot \mathbb{1}[\text{accept}]$$, so the expected reward of arm $$f$$ is $$\mu_f(h) = f \, p(f, h)$$.

Three ground truths, from friendly to hostile:

```python
FEES = np.array([3., 5., 7., 9.])

def p_linear(h):                     # truth A: acceptance linear in h, so mu_f(h) is linear
    return np.stack([0.9-0.1*h, 0.7+0*h, 0.3+0.4*h, 0.1+0.5*h], -1)

def wtp_mono(h):  return 3 + 7*h     # truth B: willingness to pay rises through the day
def wtp_peaks(h):                    # truth C: lunch and dinner peaks, flat otherwise
    return 4 + 4*(np.exp(-((h-0.33)/0.07)**2) + np.exp(-((h-0.75)/0.07)**2))

def p_logit(wtp, k):                 # accept if the fee is below willingness to pay, softly
    return lambda h: sigmoid(k*(wtp(h)[..., None] - FEES))

P = {"linear": p_linear, "monotone": p_logit(wtp_mono, 1.0), "peaks": p_logit(wtp_peaks, 1.2)}
def mu(scen, h): return FEES * P[scen](h)
```

The logistic acceptance $$\sigma(k(v(h) - f))$$ is the standard discrete-choice model: the customer has a willingness to pay $$v(h)$$ and accepts a fee below it most of the time. Under truth B, $$v$$ rises linearly through the day. Under truth C, $$v$$ is 4 euros off-peak and 8 euros at the top of two one-hour peaks around 13:00 and 19:15. In both cases $$\mu_f(h)$$ is **not** linear in $$h$$, even though the thing inside the sigmoid is.

Because we wrote the ground truth, the optimal policy is a one-line computation: $$f^*(h) = \arg\max_f \mu_f(h)$$ on a grid of 1,001 hours. Here it is, with the revenue per order it earns on average over the day, and the revenue of the best **fixed** fee, which is what a non-contextual bandit would converge to.

| truth | optimal fee by hour | oracle revenue per order | best fixed fee |
|---|---|---|---|
| A linear | 5 € until 15:31, then 7 €, then 9 € from 18:35 | 3.924 € | 5 € or 7 €: 3.500 € |
| B monotone | 3 € until 12:37, 5 € until 18:06, then 7 € | 4.041 € | 5 €: 3.485 € |
| C peaks | 3 € off-peak; 5 € on the shoulders of each peak (11:49–12:38, 13:17–14:06, 18:07–18:56, 19:35–20:24); 7 € at the summits (12:38–13:17 and 18:56–19:35) | 3.006 € | 3 €: 2.564 € |

Truth C is the interesting one. Context is worth 17 % of revenue there (3.006 vs 2.564), and all of it is concentrated in two 2-hour windows. A few values of $$\mu$$ show why:

| hour | $$h$$ | 3 € | 5 € | 7 € | 9 € | best |
|---|---|---|---|---|---|---|
| 09:30 | 0.10 | 2.31 | 1.16 | 0.19 | 0.02 | 3 € |
| 11:54 | 0.26 | 2.85 | 3.19 | 0.96 | 0.13 | 5 € |
| 13:00 | 0.33 | 2.99 | 4.87 | **5.38** | 2.08 | 7 € |
| 15:30 | 0.50 | 2.31 | 1.17 | 0.19 | 0.02 | 3 € |
| 19:15 | 0.75 | 2.99 | 4.87 | **5.38** | 2.08 | 7 € |
| 21:30 | 0.90 | 2.33 | 1.20 | 0.20 | 0.02 | 3 € |

Off-peak, 7 € earns 0.19 €: almost nobody accepts. At the summit it earns 5.38 €, the best of any fee at any hour. An arm that is terrible 75 % of the time and the best 10 % of the time is exactly the kind of structure a line cannot represent.

## 3. The algorithm and the experiment

The LinUCB is the disjoint model from part 2, with one implementation change: instead of inverting $$A_a$$ every round, the inverse is maintained with the Sherman-Morrison update, which is what you would do in production. Rewards are divided by 9 so that they lie in $$[0, 1]$$ and $$\alpha$$ keeps its usual meaning.

```python
class LinUCB:
    def __init__(s, d, alpha, lam=1.0):
        s.Ainv = np.tile(np.eye(d)/lam, (K, 1, 1))   # one A^-1 per arm, starts at I/lambda
        s.b = np.zeros((K, d)); s.alpha = alpha
    def theta(s): return np.einsum('kij,kj->ki', s.Ainv, s.b)   # theta_a = A_a^-1 b_a, all arms at once
    def ucb(s, x):
        mean = s.theta() @ x                 # predicted reward of each arm
        Ax = s.Ainv @ x                      # (K, d)
        width = np.sqrt(np.maximum(Ax @ x, 0.0))   # sqrt(x^T A_a^-1 x), the "how often have I seen x" term
        return mean + s.alpha*width, mean, width
    def update(s, a, x, r):
        Ax = s.Ainv[a] @ x
        s.Ainv[a] -= np.outer(Ax, Ax) / (1.0 + x @ Ax)   # Sherman-Morrison: A^-1 after adding x x^T
        s.b[a] += r * x
```

The one line to keep in mind is `width`. It depends on $$x$$ and on the matrix of past contexts for that arm, and on nothing else. The rewards observed never enter it. If the model is wrong, nothing in this line will notice.

The experiment varies the **feature map** $$\phi(h)$$ while keeping the algorithm, $$\alpha = 1$$, $$\lambda = 1$$, 50,000 rounds and ten seeds fixed:

| name | $$\phi(h)$$ | $$d$$ | what it can represent |
|---|---|---|---|
| raw | $$(1, h)$$ | 2 | a line |
| poly3 | $$(1, h, h^2, h^3)$$ | 4 | one or two gentle bends |
| poly6 | powers up to $$h^6$$ | 7 | a few bends, wild at the edges |
| fourier3 | $$(1, \sin 2\pi k h, \cos 2\pi k h)_{k=1..3}$$ | 7 | periodic shapes with up to 3 cycles per day |
| rbf21 | 1 plus 21 Gaussian bumps, centres every 0.05, width 0.05 | 22 | any smooth curve whose features are 45 minutes wide or more |
| bins24 | one-hot of 24 bins of 37.5 minutes | 24 | a step function; a tabular UCB1 per bin |

Three measurements per run:

- **cumulative regret** $$\sum_t \mu^*(h_t) - \mu_{a_t}(h_t)$$ in euros, against the oracle, at checkpoints;
- the **value of the final greedy policy**: the fee $$\arg\max_a \hat\theta_a^\top \phi(h)$$ at each of the 1,001 grid hours, scored with the true $$\mu$$, averaged over the day. This is what you would deploy if you froze the model;
- **agreement**: the fraction of grid hours where that fee equals the oracle's.

## 4. Truth A: when the model is right

| features | $$d$$ | regret at 1k | at 10k | at 50k | policy value | agreement |
|---|---|---|---|---|---|---|
| raw | 2 | 201 | 514 | **807 ± 272** | 3.920 | 0.94 |
| poly3 | 4 | 188 | 501 | 931 | 3.918 | 0.92 |
| poly6 | 7 | 196 | 686 | 1,685 | 3.905 | 0.88 |
| fourier3 | 7 | 352 | 1,400 | 3,690 | 3.883 | 0.86 |
| rbf21 | 22 | 460 | 2,095 | 4,318 | 3.906 | 0.86 |
| bins24 | 24 | 470 | 2,216 | 4,695 | 3.896 | 0.82 |
| oracle | | 0 | 0 | 0 | 3.924 | 1.00 |

Nothing surprising, which is the point of a control. With raw features LinUCB reaches 99.9 % of the oracle and its regret curve flattens: 807 euros over 50,000 orders is 1.6 cents per order and falling. Every richer feature map also converges, but pays for its extra parameters: regret grows roughly with $$\sqrt d$$ as the theory says, and bins24 spends six times what raw spends to learn the same two lines. The tabular version has to learn each of its 24 bins separately, with no sharing between neighbouring hours.

Lesson one: features are not free. If you know the relationship is linear, say so.

## 5. Truth B: a monotone curve through a straight ruler

Under truth B every $$\mu_f(h)$$ is a rising sigmoid. A line through a sigmoid is a decent approximation in the middle and wrong at both ends.

| features | $$d$$ | regret at 50k | slope 20k→50k (€/order) | policy value | agreement |
|---|---|---|---|---|---|
| raw | 2 | 1,707 ± 225 | 0.017 | 4.027 | 0.91 |
| poly3 | 4 | **579 ± 79** | 0.002 | 4.040 | 0.98 |
| poly6 | 7 | 541 ± 73 | 0.003 | 4.040 | 0.98 |
| fourier3 | 7 | 2,777 | 0.035 | 4.012 | 0.96 |
| rbf21 | 22 | 2,617 | 0.019 | 4.040 | 0.98 |
| bins24 | 24 | 2,941 | 0.022 | 4.037 | 0.97 |
| oracle | | 0 | | 4.041 | 1.00 |

Raw LinUCB still captures almost all the value: 4.027 against 4.041, or 99.7 % of the oracle, and 15 % above the best fixed fee. If you only looked at revenue you would call this a success. Two things say otherwise.

First, the regret **slope**. Between rounds 20,000 and 50,000 raw LinUCB loses 1.7 cents per order, and that number is not going down. With poly3 it is 0.2 cents and falling. A constant slope is linear regret: a cost per decision that no amount of data removes.

Second, where it loses. The final raw policy charges 5 € for the whole lunch window, where the oracle switches from 3 € to 5 € at 12:37, and charges 5 € for 16 % of the dinner window where 7 € is right. These are the crossing points, and crossing points are exactly where a biased line misranks arms. Here is seed 0's fitted model at a few hours, true value / predicted value, in euros:

| hour | 3 € true / pred | 5 € | 7 € | 9 € |
|---|---|---|---|---|
| 09:30 | 2.00 / 2.00 | 1.07 / 1.72 | 0.25 / **1.10** | 0.04 / 0.00 |
| 15:30 | 2.91 / **3.40** | 4.09 / 3.92 | 2.64 / **3.72** | 0.68 / 0.00 |
| 21:30 | 2.99 / **4.80** | 4.93 / 6.13 | 6.36 / 6.34 | 5.17 / 0.00 |

The 7 € line predicts 1.10 € at 09:30 where the truth is 0.25 €, and the 3 € line predicts 4.80 € at 21:30 where the truth is 2.99 €. Neither error changes the argmax at those hours, which is why the damage is small. The 9 € arm was pulled 26 times in 50,000 rounds and its model is simply zero; the oracle never uses it either, so that costs nothing here. A sigmoid is a kind case: it is monotone, so a line gets the ranking mostly right and the bias only bites near the crossings.

Note fourier3: it is worse than raw. Periodic features force $$\phi(0) = \phi(1)$$, so the model must predict the same revenue at 08:00 and at 23:00, which is exactly what truth B is not. A feature map is also an assumption. The wrong one costs more than none.

## 6. Truth C: the contextual bandit that learned a fixed price

| features | $$d$$ | regret at 1k | at 10k | at 50k | slope 20k→50k | policy value | agreement |
|---|---|---|---|---|---|---|---|
| raw, $$\alpha = 1$$ | 2 | 580 | 4,662 | **22,344 ± 169** | 0.441 | **2.564** | 0.69 |
| raw, $$\alpha = 0.5$$ | 2 | 506 | 4,512 | 22,172 | 0.441 | 2.564 | 0.69 |
| raw, $$\alpha = 2$$ | 2 | 731 | 5,142 | 22,976 | 0.444 | 2.564 | 0.69 |
| raw, $$\alpha = 4$$ | 2 | 904 | 6,316 | 24,956 | 0.458 | 2.564 | 0.69 |
| poly3 | 4 | 581 | 4,668 | 21,308 | 0.413 | 2.602 | 0.68 |
| poly6 | 7 | 560 | 3,980 | 16,680 | 0.310 | 2.709 | 0.72 |
| fourier3 | 7 | 386 | 1,019 | 2,447 | 0.034 | 2.977 | 0.90 |
| bins24 | 24 | 687 | 2,137 | 4,192 | 0.045 | 2.972 | 0.89 |
| rbf21 | 22 | 555 | 1,521 | **2,108 ± 236** | 0.011 | **3.003** | 0.98 |
| best fixed fee (3 €) | | | | | 0.442 | 2.564 | 0.69 |
| oracle | | 0 | 0 | 0 | 0 | 3.006 | 1.00 |

Read the raw row against the last two. LinUCB's final policy value is 2.564 euros per order, to three decimals the value of charging 3 € to everyone. Its regret slope is 0.441 euros per order, to three decimals the gap between the oracle and the fixed price. Over ten seeds the standard deviation of the policy value is 0.000. **The contextual bandit converged to the non-contextual answer**, and it did so reliably. The context was available at every round and it was used, in the sense that $$\theta$$ had a slope coefficient. It just did not matter.

Here is the pull count for seed 0 over 50,000 rounds: 3 € was played 49,865 times, 5 € 89 times, 7 € 23 times, 9 € 23 times. The arm that earns 5.38 € at the peaks was tried 23 times in the whole experiment, and the run ended with its upper confidence bound at 13:00 equal to 1.90 €, below the 2.59 € bound of the 3 € arm. It will never be tried again.

### 6.1 The mechanism, step by step

Seed 0's model at the end, true value / predicted value / confidence width, in euros:

| hour | 3 € | 5 € | 7 € | 9 € |
|---|---|---|---|---|
| 09:30 | 2.31 / 2.51 ± 0.07 | 1.16 / 1.16 ± 1.23 | 0.19 / 0.00 ± 2.28 | 0.02 / 0.00 ± 2.32 |
| **13:00** | 2.99 / 2.54 ± 0.05 | **4.87** / 1.16 ± 0.99 | **5.38** / 0.00 ± 1.90 | 2.08 / 0.00 ± 1.92 |
| 15:30 | 2.31 / 2.57 ± 0.04 | 1.17 / 1.17 ± 0.95 | 0.19 / 0.00 ± 1.84 | 0.02 / 0.00 ± 1.84 |
| **19:15** | 2.99 / 2.61 ± 0.05 | **4.87** / 1.17 ± 1.15 | **5.38** / 0.00 ± 2.11 | 2.08 / 0.00 ± 2.10 |

1. **Early rounds.** All widths are large, so every arm is tried at random hours. Three quarters of the day is off-peak, so the 7 € arm's first twenty-odd pulls mostly land where it earns 0.19 €. Its fitted line settles near zero.
2. **The line speaks for hours it has not seen.** With $$\phi(h) = (1, h)$$, an observation at 15:30 moves the prediction at 13:00 by almost as much as an observation at 13:00 would. Twenty off-peak samples are, to this model, strong evidence about the peaks. A correctly specified model would have no such leakage: a 15:30 sample would say nothing about 13:00.
3. **The width shrinks regardless.** Twenty-three pulls bring the 7 € arm's width at 13:00 down to 1.90 €. The true value there is 5.38 €, the prediction is 0.00 €, so the error is 5.38 € and the confidence interval covers 1.90 €. The interval is supposed to contain the truth with high probability. It does not, by a factor of nearly three, because the interval is for a quantity that does not exist: the "true slope" of a two-peak curve.
4. **The bound closes the door.** $$0.00 + 1.90 < 2.54 + 0.05$$. The upper bound of 7 € is below the lower bound of 3 € at every hour. By the algorithm's own rule, 7 € is dominated and is never played again. There is no mechanism to reopen it: widths only shrink.

Step 3 is the whole story. The UCB width is a statement about variance. Misspecification is bias. $$\alpha$$ multiplies the variance term, so raising it buys more early exploration and a slower closing of the door, but the door still closes, because the bias is constant and the width is not. The table shows it: $$\alpha = 4$$ pays over 50 % more regret in the first 1,000 rounds for the privilege of reaching the same fixed price.

### 6.2 Is it the data or the model?

One might hope that with better exploration the 7 € line would have been fitted on more peak-hour samples and come out higher. Compute the best possible line: ordinary least squares of each true $$\mu_f(h)$$ against $$(1, h)$$ over a uniform day, which is what infinite data from a uniform exploration policy would give.

| arm | best linear fit | at 13:00 | max error |
|---|---|---|---|
| 3 € | $$2.50 + 0.12h$$ | 2.54 | 0.45 |
| 5 € | $$2.00 + 0.53h$$ | 2.17 | 2.69 |
| 7 € | $$0.94 + 0.47h$$ | 1.10 | 4.29 |
| 9 € | $$0.23 + 0.13h$$ | 0.27 | 1.81 |

Even with perfect data, the 3 € line is on top at every hour of the day. The best possible linear model of this problem **is** the fixed price. In the language of the [reward design post]({% post_url 2026-12-31-reward-design %}), this is a specification failure, not an optimisation failure: the algorithm found the optimum of the problem it was given. No amount of data, exploration or tuning changes the answer, because the answer to the question asked is 3 €.

### 6.3 Compared with the true solution

The oracle and the learned policies, by part of the day. The fee split is the share of hours in that window where each fee is chosen; the value is revenue per order in that window.

| window | policy | 3 € | 5 € | 7 € | value | % of oracle |
|---|---|---|---|---|---|---|
| off-peak (11 h) | oracle | 97 % | 3 % | 0 | 2.42 | |
| | raw | 100 % | 0 | 0 | 2.41 | 100 % |
| | rbf21 | 96 % | 4 % | 0 | 2.41 | 100 % |
| lunch 11:54–14:00 | oracle | 0 | 70 % | 30 % | 4.52 | |
| | raw | 100 % | 0 | 0 | 2.96 | **66 %** |
| | poly3 | 100 % | 0 | 0 | 2.96 | 66 % |
| | bins24 | 0 | 79 % | 21 % | 4.41 | 98 % |
| | fourier3 | 0 | 94 % | 6 % | 4.43 | 98 % |
| | rbf21 | 0 | 74 % | 26 % | 4.51 | 100 % |
| dinner 18:12–20:18 | oracle | 0 | 69 % | 31 % | 4.53 | |
| | raw | 100 % | 0 | 0 | 2.96 | **65 %** |
| | poly3 | 60 % | 40 % | 0 | 3.55 | 78 % |
| | bins24 | 0 | 100 % | 0 | 4.42 | 98 % |
| | rbf21 | 0 | 74 % | 26 % | 4.51 | 100 % |

Off-peak, every method agrees with the oracle, because off-peak the problem is easy: 3 € wins by a mile and a line can say so. The entire loss of raw LinUCB sits in the four peak hours, where it leaves 35 % of revenue on the table. In a business where the peaks are also where the volume is, the loss would be larger than the 15 % day-average suggests.

### 6.4 Which fixes work, and what they cost

**Polynomials fail.** poly3 and poly6 are barely better than raw. A degree-3 polynomial cannot make two narrow bumps, and least squares, dominated by the 75 % of the day that is flat, flattens whatever bump it could make. poly6 finds part of a peak (policy value 2.71) by fitting a wiggle that happens to land in the right place. This is the general lesson about polynomials: they are global, so every data point moves the fit everywhere, and they do not know that 13:00 and 15:30 should be allowed to differ.

**Fourier features work.** With three harmonics the model can put a bump at lunch and one at dinner. Agreement 0.90, 99 % of the oracle. Note its fit error on the 7 € arm is large where the arm is rarely pulled (it predicts $$-6.2$$ € at 15:30), but it does not matter: a bandit's model only has to be right in the region where it decides, and the width there stays large because the samples are far away in feature space.

**Bins work, and are the simplest to explain.** One-hot hour bins turn LinUCB into 24 independent UCB1 instances. Agreement 0.89, 99 % of the oracle, and the residuals are flat by construction. The cost is $$d = 24$$ with no sharing between neighbouring bins: twice the regret of fourier3, and a 37-minute bin straddling a peak edge is a bin where the optimal fee is genuinely mixed, which is why dinner comes out as 100 % 5 € instead of 69/31.

**Radial basis functions work best.** Bumps of width 0.05, every 0.05: local like bins, smooth like Fourier. Agreement 0.98, 99.9 % of the oracle, regret slope still falling at 50k. It pays $$d = 22$$ for it, which on truth A cost five times raw's regret. There is no free lunch, only lunches you know the price of.

## 7. What the theory says

Chu, Li, Reyzin and Schapire (2011) prove $$\tilde O(\sqrt{Td})$$ regret for LinUCB under realisability. Drop realisability and let $$\varepsilon$$ be the misspecification, the largest gap between the true reward and its best linear approximation over all arms and contexts. Lattimore, Szepesvári and Weisz (2020) show that the regret of any algorithm that commits to the linear model picks up an additional term of order $$\varepsilon \sqrt{d} \, T$$, linear in $$T$$, and that this is unavoidable in the worst case. Ghosh, Chowdhury and Gopalan (2017) give explicit instances where LinUCB's regret is linear and propose testing for linearity before trusting the model. Foster, Gentile, Mohri and Zimmert (2020) show that adapting to an unknown $$\varepsilon$$ is possible, at a cost, with algorithms that are not LinUCB.

Our numbers put the theory in euros. For raw features on truth C the misspecification is 4.29 € (the 7 € arm at the summit). The regret slope is 0.44 €/order, constant from round 1,000 to round 50,000. The best achievable slope by any algorithm restricted to this model class is also 0.44 €/order, because 3 € everywhere is the best policy in that class. The linear term is not a loose bound here; it is the whole regret.

The reassuring half of the theory is that the dependence is on $$\varepsilon$$, which is yours to shrink. Truth B has $$\varepsilon = 1.8$$ € and loses 0.3 % of revenue. Truth C has $$\varepsilon = 4.3$$ € and loses 15 %. The difference is not the size of $$\varepsilon$$ alone; it is whether the bias flips the argmax. A biased model that preserves the ranking of arms costs little. A biased model that inverts it where the money is costs everything.

## 8. Detecting it from logs

In production there is no oracle. But a misspecified model leaves fingerprints in the data it does have. The simplest test: take the arm you play most, bin its logged rewards by context, and compare the mean reward in each bin with what the model predicts there. Under a correct model the residuals are noise around zero in every bin. Under a wrong one they have a shape.

```python
nb = 12; bins = np.minimum((logH*nb).astype(int), nb-1)          # 12 bins of 1h15
pred = (feat(logH) * theta[logA]).sum(1) * RMAX                  # the agent's own prediction, in euros
resid = logR - pred
mean_resid = [[resid[(logA == a) & (bins == b)].mean() for b in range(nb)] for a in range(K)]
```

Mean residual of the 3 € arm, averaged over ten seeds, bin by bin from 08:00 to 23:00:

| features (bin start) | 08:00 | 09:15 | 10:30 | **11:45** | **13:00** | 14:15 | 15:30 | 16:45 | **18:00** | **19:15** | 20:30 | 21:45 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | −0.20 | −0.21 | −0.06 | **+0.40** | **+0.38** | −0.13 | −0.25 | −0.13 | **+0.34** | **+0.33** | −0.16 | −0.32 |
| rbf21 | 0.00 | 0.00 | 0.00 | −0.01 | +0.01 | 0.00 | 0.00 | 0.00 | −0.02 | 0.00 | 0.00 | 0.00 |

The raw model under-predicts the 3 € arm by 40 cents at lunch and dinner and over-predicts by 20 to 30 cents in the morning and late evening. No knowledge of the truth was needed to produce this table, only the logs and the model. Each bin holds about 4,000 samples of the 3 € arm, whose reward has a standard deviation below 1.5 €, so the standard error per bin is about 2.5 cents: the pattern is fifteen standard errors tall. The rbf21 residuals are flat. On truth A the raw residuals are flat too, within ±0.06 in every bin with more than 300 samples; the sparse bins are noisy, as they should be. The test separates the cases.

Two caveats that matter more than the test itself.

**You can only test where you have data.** The residual table for the 7 € arm under raw features is empty: 23 samples spread over 12 bins. The model is wrong by 5.38 € at 13:00 for that arm and the logs cannot show it, because the algorithm stopped collecting the evidence that would. A residual check on the exploited arm tells you the model is wrong; it cannot tell you how much a dead arm would have earned. Only forced exploration can, and that is why [part 3]({% post_url 2026-12-31-bandits-part-3-production %}) insists on an exploration floor. It is also why off-policy evaluation of a peak-pricing policy from these logs is impossible: there is no support at the peaks for any fee but 3 €.

**The deployed arm's residuals are the early-warning system.** If a context-dependent pattern appears there, the other arms' models are wrong in the same way, and the ranking the bandit relies on is suspect. Add the features that absorb the pattern (here, anything that can represent a bump at 13:00), retrain on the logs, and let the widths reopen the arms whose estimates move.

## 9. What to take away

1. **LinUCB is linear in $$\phi(x)$$, not in $$x$$.** The assumption is about your features. The algorithm has no opinion about what $$x$$ is; it has a very strong opinion that $$\phi(x)$$ is enough.
2. **The confidence width measures variance, not bias.** It will shrink to zero around a wrong answer. Raising $$\alpha$$ delays the moment and raises the bill; it does not change the destination.
3. **Misspecification costs a constant per decision, forever.** Correct models have regret that grows like $$\sqrt T$$; wrong ones like $$T$$. Look at the slope of your regret or your lift, not its level.
4. **How much it costs depends on whether the bias flips the argmax where the volume is.** A monotone truth through a line lost 0.3 %. A two-peak truth through a line lost 15 % on the day and 35 % at the peaks.
5. **Put known structure in the features.** Time of day is periodic: Fourier or bins. Distance saturates: splines or logs. Interactions you believe in: products. The [part 2]({% post_url 2026-12-31-bandits-part-2-contextual %}) advice "this is what most deployed LinUCB systems do" is advice about $$\varepsilon$$.
6. **Every feature has a price in regret.** Richer maps cost $$\sqrt d$$ on a problem that did not need them, and the wrong basis (periodic features on a non-periodic truth) costs more than none. Choose features you can defend from domain knowledge, not from a benchmark.
7. **Check residuals by segment on the arm you play most.** It is the one test you can run with no oracle and no extra traffic. A pattern there means the ranking is suspect everywhere.
8. **Keep an exploration floor.** A dead arm under a wrong model stays dead. A few percent of random fees keeps the evidence flowing, and makes the residual test and off-policy evaluation possible for the arms that matter.
9. **When the structure is unknown, do not guess a basis.** Use a model that can learn it: tree ensembles with bootstrapped Thompson sampling, or a neural bandit such as NeuralUCB, with the data cost that comes with them. The decision between "linear with good features" and "non-linear" is a decision about how much you know about the reward curve before you start.

The problem in this post is tiny: one context dimension, four arms, a shape we chose. The failure it shows is not tiny. A real pricing or recommendation system has many contexts, many of them with peaks, thresholds and saturations, and the bandit's model is linear in whatever someone put in the feature vector in a hurry. The result is rarely a crash. It is a system that quietly converges to a good fixed policy, reports a healthy lift over random, and leaves the best decisions untouched because its own confidence bounds told it they were not worth trying.

## References

- Li, L., Chu, W., Langford, J., Schapire, R. E. (2010). *A Contextual-Bandit Approach to Personalized News Article Recommendation*. WWW.
- Chu, W., Li, L., Reyzin, L., Schapire, R. E. (2011). *Contextual Bandits with Linear Payoff Functions*. AISTATS.
- Abbasi-Yadkori, Y., Pál, D., Szepesvári, C. (2011). *Improved Algorithms for Linear Stochastic Bandits*. NeurIPS.
- Ghosh, A., Chowdhury, S. R., Gopalan, A. (2017). *Misspecified Linear Bandits*. AAAI.
- Lattimore, T., Szepesvári, C., Weisz, G. (2020). *Learning with Good Feature Representations in Bandits and in RL with a Generative Model*. ICML.
- Foster, D. J., Gentile, C., Mohri, M., Zimmert, J. (2020). *Adapting to Misspecification in Contextual Bandits*. NeurIPS.
- Zhou, D., Li, L., Gu, Q. (2020). *Neural Contextual Bandits with UCB-based Exploration*. ICML.
- Lattimore, T., Szepesvári, C. (2020). *Bandit Algorithms*. Cambridge University Press. Chapters 19 and 20 on linear bandits and their confidence bounds, chapter 24 on lower bounds.
