---
title: "How to choose a reward function: one problem, eight rewards, and what the agent actually learned"
date: 2026-12-31 20:37:00 +0100
categories: [Machine Learning, Reinforcement Learning]
tags: [reinforcement-learning, reward-design, reward-shaping, reward-hacking, python]
description: "Reward design by experiment: a delivery robot in a grid world, trained with Q-learning under eight candidate reward functions, measured against one fixed metric. Sparse rewards, step costs that make the agent jump into a hole, proximity bonuses that teach loitering, progress bonuses, potential-based shaping and the sign bug that breaks it, with the arithmetic that predicts each failure before training."
math: true
---

Every post in this blog so far has treated the reward as given. In practice nobody gives it to you. The environment produces events: a parcel was delivered, a courier accepted a job, a user clicked, a pole fell over. Turning those events into a single number per step is a design decision, and it is the decision that determines what the agent will do, far more than the choice between DQN and PPO.

This post takes one small problem and solves it eight times, with eight different reward functions, using the same algorithm, the same hyperparameters and the same ten random seeds. The point is not the problem. The point is to see, in numbers, how a reward that looks reasonable produces an agent that does something else, and to leave with a procedure for catching that before training.

All code is plain NumPy, every number comes from a run, and the full script is short enough to read in one sitting.

## 1. The problem

A delivery robot lives on a 7 by 7 grid. It starts in the bottom-left corner, must go to the parcel in the top row, pick it up, and carry it to the customer in the bottom-right corner. There is a hole in the middle of the grid; falling in ends the episode. Ten percent of the time the robot's chosen move is replaced by a random one. An episode ends on delivery, on falling in the hole, or after 100 steps.

```
. . . P . . .      P parcel (0, 3)
. . . . . . .      H hole   (3, 3)
. . . . . . .      S start  (6, 0)
. . . H . . .      C customer (6, 6)
. . . . . . .
. . . . . . .
S . . . . . C
```

The shortest safe route is 18 moves. The state is the robot's position plus whether it is carrying the parcel: 98 states, 4 actions. Small enough for tabular Q-learning, and small enough to compute the **exact optimal policy** for any reward by value iteration, which will matter.

```python
class DeliveryGrid:
    def __init__(self, reward_fn, slip=0.1, seed=0):
        self.reward_fn = reward_fn
        self.slip = slip
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.pos, self.carrying, self.t = START, False, 0
        return self.state()

    def step(self, a):
        if self.rng.random() < self.slip:
            a = int(self.rng.integers(4))
        prev = (self.pos, self.carrying)
        dr, dc = MOVES[a]
        self.pos = (min(max(self.pos[0] + dr, 0), N - 1), min(max(self.pos[1] + dc, 0), N - 1))
        self.t += 1
        event = None
        if self.pos == HOLE:
            event = "hole"
        elif self.pos == PARCEL and not self.carrying:
            self.carrying = True; event = "pickup"
        elif self.pos == CUSTOMER and self.carrying:
            event = "delivered"
        done = event in ("hole", "delivered") or self.t >= MAX_STEPS
        r = self.reward_fn(prev, (self.pos, self.carrying), event)
        return self.state(), r, done, event
```

The one design choice in this class that matters for the rest of the post: the environment reports **events**, and a separate function `reward_fn(prev, cur, event)` turns them into a number. The reward is not part of the environment. It is a lens we put on it, and we are about to try eight lenses.

## 2. The metric is not the reward

Before writing any reward, write down what you actually want. Here:

- the parcel is delivered within 100 steps (**success rate**),
- in as few steps as possible (**steps**, on successful episodes),
- without falling in the hole (**hole rate**),
- and the robot does not waste time (**timeout rate**).

This is the **evaluation metric**. It is computed by running the learned greedy policy for 200 episodes and counting. It does not change for the rest of the post, whatever reward we train with. The whole discipline of reward design rests on keeping these two things separate: the reward is what the optimiser sees, the metric is what you care about, and your job is to make the first a good proxy for the second.

```python
def evaluate(Q, episodes=200, seed=1_000):
    """The metric that never changes: delivered within 100 steps, how fast, how often in the hole."""
    env = DeliveryGrid(r_sparse, seed=seed)         # the reward passed here is irrelevant; only events are counted
    delivered, steps, holes, timeouts = 0, [], 0, 0
    for _ in range(episodes):
        s, done = env.reset(), False
        while not done:
            s, _, done, event = env.step(int(np.argmax(Q[s])))
        if event == "delivered": delivered += 1; steps.append(env.t)
        elif event == "hole": holes += 1
        else: timeouts += 1
    return dict(success=delivered / episodes, steps=np.mean(steps), hole=holes / episodes, timeout=timeouts / episodes)
```

## 3. The candidates

Eight reward functions, each a few lines. They are the things a reasonable person would try, roughly in the order a reasonable person would try them.

```python
def r_sparse(prev, cur, event):
    return 1.0 if event == "delivered" else 0.0

def r_step_cost(prev, cur, event):
    """Sparse goal plus a small cost per step; the hole ends the episode with no extra penalty."""
    return 1.0 if event == "delivered" else -0.01

def r_big_step_cost(prev, cur, event):
    """Same, with a step cost ten times larger."""
    return 1.0 if event == "delivered" else -0.1

def r_step_cost_hole(prev, cur, event):
    """Step cost and an explicit penalty for the hole."""
    if event == "delivered": return 1.0
    if event == "hole": return -1.0
    return -0.01

def r_proximity(prev, cur, event):
    """Step cost plus a bonus for being next to the current target (meant to help)."""
    if event == "delivered": return 1.0
    pos, carrying = cur
    return -0.01 + (0.05 if manhattan(pos, target_of(carrying)) <= 1 else 0.0)

def r_progress(prev, cur, event):
    """Step cost plus +0.1 whenever the robot gets closer to its target. Moving away costs nothing extra."""
    if event == "delivered": return 1.0
    if event == "pickup": return -0.01 + 0.1
    (p0, c0), (p1, c1) = prev, cur
    closer = manhattan(p1, target_of(c1)) < manhattan(p0, target_of(c0))
    return -0.01 + (0.1 if closer else 0.0)

def potential(pos, carrying):
    """Phi(s): minus the remaining distance (through the parcel if not yet carrying), scaled."""
    d = manhattan(pos, CUSTOMER) if carrying else manhattan(pos, PARCEL) + manhattan(PARCEL, CUSTOMER)
    return -0.05 * d

def r_potential(prev, cur, event):
    """Step cost, hole penalty, and potential-based shaping F = gamma * Phi(s') - Phi(s)."""
    if event == "delivered": return 1.0
    if event == "hole": return -1.0
    return -0.01 + GAMMA * potential(*cur) - potential(*prev)

def r_potential_shifted(prev, cur, event):
    """Same shaping with Phi shifted by +0.9 so that Phi >= 0 everywhere."""
    if event == "delivered": return 1.0
    if event == "hole": return -1.0
    phi = lambda pos, c: potential(pos, c) + 0.9
    return -0.01 + GAMMA * phi(*cur) - phi(*prev)
```

The agent is the tabular Q-learning of [part 1 of the deep RL series]({% post_url 2026-12-31-deep-rl-part-1-q-learning %}): $$\alpha = 0.1$$, $$\gamma = 0.95$$, $$\epsilon = 0.1$$, table initialised at zero, 3,000 episodes, snapshots at 100, 300, 1,000 and 3,000 episodes, ten seeds per reward. Nothing changes between rewards except the reward.

## 4. Before training: evaluate behaviours, not rewards

Here is the single most useful habit in reward design, and it costs nothing. Write down three or four **behaviours** the agent might plausibly end up with, including the ones you do not want, and compute the discounted return of each one under each candidate reward. If a reward gives a bad behaviour a higher return than the good one, no algorithm will save you.

Four behaviours for our robot, all slip-free:

- **Deliver in 18**: the shortest safe route.
- **Hole in 6**: walk straight into the hole.
- **Loiter by the parcel**: walk to the cell next to the parcel, then step back and forth beside it for the rest of the 100 steps.
- **Stand still**: push against the wall at the start for 100 steps.

| Behaviour | Sparse | Step 0.01 | Step 0.10 | Step + hole | Proximity | Progress | Potential, $$\Phi < 0$$ | Potential, $$\Phi \ge 0$$ |
|---|---|---|---|---|---|---|---|---|
| Deliver in 18 | **0.418** | **0.302** | -0.746 | **0.302** | **0.359** | **1.466** | **1.181** | **0.657** |
| Hole in 6 | 0.000 | -0.053 | **-0.530** | -0.819 | -0.053 | 0.477 | -0.422 | -0.626 |
| Loiter by the parcel | 0.000 | -0.199 | -1.988 | -0.199 | 0.156 | 1.115 | 0.698 | -0.196 |
| Stand still | 0.000 | -0.199 | -1.988 | -0.199 | -0.199 | -0.199 | 0.696 | -0.199 |

The bold entry is each reward's favourite among the four. Read the columns.

- **Sparse**: delivering is the only behaviour worth anything. Correct, but the other three are all exactly zero, so the reward gives no gradient between "bad" and "very bad". That is a learning problem, not a specification problem.
- **Step cost 0.01**: delivering wins, but the hole ($$-0.053$$) is a close second and far better than wandering ($$-0.199$$). Remember that number.
- **Step cost 0.10**: the **hole wins**. Eighteen steps at $$-0.1$$ cost more than the discounted $$+1$$ is worth, so the cheapest thing to do is to end the episode as fast as possible. This reward asks for suicide.
- **Step cost + hole penalty**: delivering wins and the hole is the worst option. Nothing to object to.
- **Proximity bonus**: delivering still wins, but loitering has gone from $$-0.199$$ to $$+0.156$$. Standing next to the parcel now pays. The ranking is right; the margins are wrong.
- **Progress bonus**: delivering wins at 1.466, but loitering is at 1.115 and even the hole is at $$+0.477$$, because the robot collects progress bonuses on its way to the hole. The reward hands out most of its value for *approaching* things rather than for finishing.
- **Potential shaping with $$\Phi < 0$$**: delivering wins, but **standing still earns 0.696**. A shaping scheme designed to be harmless pays the robot to do nothing. Section 6.6 explains why.
- **Potential shaping with $$\Phi \ge 0$$**: delivering wins, every other behaviour is negative. Same theory as the previous column, different constant, completely different table.

Twenty minutes with this table predicts most of what follows. It does not predict everything, which is the second half of the lesson.

## 5. After training: what the agent found

### 5.1 Learning curves

Success rate of the greedy policy, averaged over ten seeds, at four checkpoints. Steps are averaged over successful episodes only.

| Reward | 100 ep | 300 ep | 1,000 ep | 3,000 ep | Steps at 3,000 | Hole at 3,000 | Timeout at 3,000 |
|---|---|---|---|---|---|---|---|
| Sparse | 0.00 | 0.42 | 0.98 | 0.99 | 20.6 | 0.01 | 0.00 |
| Step cost 0.01 | 0.00 | 0.00 | 0.00 | **0.00** | | **1.00** | 0.00 |
| Step cost 0.10 | 0.00 | 0.00 | 0.00 | **0.00** | | **1.00** | 0.00 |
| Step cost + hole -1 | 0.02 | 0.98 | 1.00 | 1.00 | 20.1 | 0.00 | 0.00 |
| Proximity bonus | 0.24 | 0.83 | 0.84 | 0.87 | **45.5** | 0.01 | **0.13** |
| Progress bonus | 0.21 | 0.28 | 0.53 | 0.81 | 27.8 | 0.06 | 0.13 |
| Potential, $$\Phi < 0$$ | 0.41 | 0.54 | 0.67 | 0.70 | 30.2 | 0.00 | **0.30** |
| Potential, $$\Phi \ge 0$$ | **0.95** | **0.98** | 0.99 | 1.00 | 20.2 | 0.01 | 0.00 |

### 5.2 What the reward specified vs what the optimiser found

The second table is the one most reward-design discussions skip. Because the MDP is small, we can run value iteration on the true dynamics for each reward and get its **exact optimal policy**: the behaviour the reward actually asks for, with no learning involved. Then we score that optimal policy with the same metric, and compare with what Q-learning reached.

| Reward | $$V^*(\text{start})$$ | Optimal policy: success | Optimal policy: hole | Q-learning after 3,000 ep: success |
|---|---|---|---|---|
| Sparse | 0.383 | 1.00 | 0.00 | 0.99 |
| Step cost 0.01 | 0.260 | **1.00** | 0.00 | **0.00** |
| Step cost 0.10 | -0.573 | **0.00** | **1.00** | 0.00 |
| Step cost + hole -1 | 0.259 | 1.00 | 0.00 | 1.00 |
| Proximity bonus | 0.399 | **0.87** | 0.00 | 0.87 |
| Progress bonus | 1.427 | 1.00 | 0.00 | 0.81 |
| Potential, $$\Phi < 0$$ | 1.140 | **1.00** | 0.00 | **0.70** |
| Potential, $$\Phi \ge 0$$ | 0.585 | 1.00 | 0.00 | 1.00 |

Two different failures hide in the same "success 0.00" rows, and this table separates them.

- **Specification failure**: the reward's own optimal policy is bad. *Step cost 0.10* (optimum: always jump in the hole) and *proximity bonus* (optimum: deliver only 87 percent of the time, taking 46 steps) are in this category. No amount of training, tuning or compute fixes these. You wrote down the wrong objective.
- **Optimisation failure**: the reward's optimal policy is fine, but the learning algorithm did not find it. *Step cost 0.01* (optimum delivers with value 0.26; Q-learning jumped in the hole in 100 percent of runs), *potential shaping with $$\Phi < 0$$* (optimum delivers; 3 of 10 seeds learned to stand still), and *progress bonus* (optimum delivers; learning was slow and hole-prone). These can be fixed by better exploration, more training or a different algorithm, but they can **also** be fixed by changing the reward, and that is usually cheaper.

When you have a simulator small enough for an oracle, build this table. When you do not, the canned-behaviour table of section 4 is the approximation.

## 6. Case by case

### 6.1 Sparse: correct but silent

The reward is a perfect specification: $$+1$$ for exactly the thing we want. For 100 episodes the agent learns nothing, because it has never delivered and every return is zero. Once a few random episodes stumble onto a delivery, the value propagates backwards one cell per visit and the policy snaps into place: 42 percent success at 300 episodes, 98 percent at 1,000. On an 18-step problem with random exploration this is fine. On a 200-step problem it would never start. Sparse rewards are the right **specification** and the wrong **learning signal**, and most of reward shaping is about adding signal without changing the specification.

### 6.2 Step cost 0.01: the hole as an exit

The most instructive failure in the set. The reward is almost identical to the best one (step cost plus hole penalty): the only difference is that falling in the hole costs the normal $$-0.01$$ for the step and nothing more. By specification, delivering is optimal (0.302 against $$-0.053$$ for the hole). By the end of training, **every one of ten agents walks into the hole on every episode**.

The arithmetic of the trap. The Q table starts at zero. Early on, the agent wanders; a wandering policy that never delivers has value about $$-0.01 / (1 - 0.95) = -0.2$$ from any state. Entering the hole costs $$-0.01$$ once and then **nothing**, because the episode is over. So from the agent's early point of view the hole is worth $$-0.01$$ and everything else is worth $$-0.2$$. The hole is the best thing it knows. Q-learning is greedy with probability 0.9, so once the path to the hole has the highest values along it, the agent takes it on almost every episode, and the 18-step delivery sequence is never explored to completion. The specification is right; the optimiser never sees the region of state space where the specification pays off.

General form of the lesson: **any reward where terminating is cheaper than continuing creates an attractor at the nearest exit**. Step costs make continuing expensive. If termination is not priced, the agent will buy it. The fix is in the next row.

### 6.3 Step cost 0.10: asking for it

Same mechanism, but now the specification agrees with the trap. With a step cost of $$0.1$$, the 18 safe steps to the customer cost $$0.1 \times (1 + 0.95 + \dots + 0.95^{17}) \approx 1.17$$ in discounted terms, more than the discounted $$+1$$ reward is worth, so the optimal return from the start is negative and the least negative option is the hole, six steps away. The agent is not misbehaving. It is doing exactly what it was told. Step costs have to be **small relative to the goal reward and the horizon**; the ratio $$\text{step cost} \times \text{expected steps} / \text{goal reward}$$ should stay well below one.

### 6.4 Step cost + hole penalty: say what you mean

Add $$-1$$ for the hole and both problems vanish: 98 percent success at 300 episodes, 100 percent from 1,000, 20 steps on average (the shortest route is 18, the slip adds two). The hole is now the worst outcome by specification *and* repulsive during learning, since a $$-1$$ next to the hole is far below the $$-0.2$$ of wandering. The reward now penalises every outcome we do not want, explicitly. That sounds obvious. The step-cost-0.01 agent is what happens when it is left implicit.

### 6.5 Proximity bonus: paying for the proxy

A natural idea: the agent struggles to find the parcel, so pay it a little for being near the parcel. The learned policy walks to the cell beside the parcel and **oscillates there**, collecting 0.05 per step, for 13 percent of episodes until the time limit; in the others, the slip eventually pushes it onto the parcel by accident and it carries on. The greedy trace from one seed, slip-free, makes it plain:

```
(6,0) (5,0) (5,1) (4,1) (3,1) (2,1) (1,1) (0,1) (0,2) (0,2) (0,2) (0,2) (0,2) (0,2) ...
```

It reaches $$(0, 2)$$, adjacent to the parcel at $$(0, 3)$$, and bumps the wall forever. And this is **by specification**: the value-iteration optimum under this reward also fails 13 percent of the time and takes 46 steps, because harvesting the bonus and delivering late is genuinely what the reward prefers. We rewarded a **proxy** (being near the parcel) for the thing we wanted (picking it up), and the agent found that the proxy is available without the thing. Every "reward hacking" story in the literature has this shape. Never pay for a correlate of success that can be obtained without success.

### 6.6 Progress bonus: good direction, wrong accounting

Pay $$+0.1$$ each time the robot gets closer to its target, nothing extra when it moves away. Delivering is still the specified optimum, but look at the canned table: the hole is worth $$+0.477$$ under this reward, because the robot collects progress bonuses on the way to it, and loitering is worth 1.115 because stepping away ($$-0.01$$) and stepping back ($$+0.09$$) nets $$+0.08$$ every two steps. During learning this shows up as a 68 percent hole rate at 100 episodes (the hole is on the direct line to the parcel and nothing says to avoid it) and a 13 percent timeout rate at the end (the oscillation). Success reaches 81 percent, the slowest of the rewards that eventually work.

The defect is the **asymmetry**: approach is rewarded, retreat is not penalised by the same amount, so a closed loop has positive net reward. Making the bonus symmetric ($$+0.1$$ closer, $$-0.1$$ farther) removes the loop profit, and is almost exactly what the next reward does in a principled way.

### 6.7 Potential-based shaping: the theorem and the sign

Ng, Harada and Russell (1999) proved that adding a shaping term of the form

$$
F(s, s') = \gamma \, \Phi(s') - \Phi(s)
$$

for **any** function $$\Phi$$ of the state leaves the optimal policy unchanged. Along any trajectory the shaping terms telescope, so every policy's value shifts by the same amount $$-\Phi(s_0)$$ and the ranking of policies is preserved. Choose $$\Phi$$ as minus the remaining distance, and the agent gets a dense signal pointing toward the goal with a guarantee that it cannot change what "optimal" means. This is the textbook way to add signal without changing the specification, and it is what the symmetric progress bonus should have been.

Our first version used $$\Phi(s) = -0.05 \times \text{remaining distance}$$, which is negative everywhere. Specification: fine, value iteration says the optimum delivers. Learning: 70 percent success, with 3 of 10 seeds converging to a policy that **stands at the start pushing the wall for 100 steps**.

The arithmetic. For a self-loop, $$s' = s$$, the shaping term is $$F = \gamma\Phi(s) - \Phi(s) = (\gamma - 1)\Phi(s)$$. At the start, $$\Phi = -0.05 \times 18 = -0.9$$, so $$F = -0.05 \times (-0.9) = +0.045$$, and the reward for standing still is $$-0.01 + 0.045 = +0.035$$ per step, which over 100 steps is worth 0.696. Moving toward the goal pays more (0.0825 per step), so delivering is still optimal (1.181), but **standing still is a positive-reward local optimum**, and from a zero-initialised table, the first positive thing the agent finds is what $$\epsilon$$-greedy locks onto. Three seeds found the wall before they found the route.

The theorem is not wrong. It says the optimal policy is unchanged, and it is. It says nothing about which local optima a particular learning algorithm will fall into on the way. With $$\gamma < 1$$, a negative potential makes every self-loop profitable by $$(1 - \gamma)|\Phi(s)|$$, and that profit is largest exactly at the start, where $$|\Phi|$$ is largest.

Shift the potential by a constant so that $$\Phi \ge 0$$ everywhere ($$\Phi' = \Phi + 0.9$$): the optimal policy is identical by the same theorem, standing still now costs $$-0.01 - 0.045 = -0.055$$ per step, and the learning curve becomes the best in the set: **95 percent success after 100 episodes**, against 0 percent for sparse and 2 percent for step-cost-plus-hole. Twenty-three steps at 100 episodes, 20.2 at 3,000. Same theorem, same information, one constant, and the difference between the worst-learning dense reward and the best.

The rule: with discounting, choose $$\Phi \ge 0$$ with $$\Phi = 0$$ at the goal, or equivalently define $$\Phi$$ as "distance already covered" rather than "distance remaining". Then $$F$$ is negative on every self-loop and the shaping can only ever push toward the goal.

## 7. A procedure

Collected from the eight experiments.

1. **Write the evaluation metric first**, in code, independent of the reward. Success, cost, safety, time. It never changes during the project.
2. **Start from the sparsest reward that expresses the goal.** It is the specification. Everything you add afterwards is a learning aid and must be checked against it.
3. **Price every outcome you do not want, explicitly.** Termination included. If ending the episode is ever cheaper than continuing, the agent will end the episode.
4. **Keep step costs small relative to the goal reward times the horizon.** A step cost is a statement about how much time is worth; check that the statement is true.
5. **Never reward a proxy that can be obtained without the goal.** Proximity, engagement, activity, speed: ask "can the agent farm this without finishing?" If yes, it will.
6. **If you add dense signal, make it potential-based**, with $$\Phi \ge 0$$ and $$\Phi = 0$$ at the goal, so that no loop is profitable and the optimal policy is provably unchanged.
7. **Before training, score three or four canned behaviours**, good and bad, under every candidate reward. Fix any reward where a bad behaviour scores within a factor of two of the good one.
8. **After training, separate specification from optimisation.** If you can compute the reward's true optimum (small MDP, or a strong solver), score it with the metric. If the optimum is bad, change the reward. If the optimum is good and the agent is bad, you have a learning problem, which may still be cheapest to fix in the reward.
9. **Watch the timeout and loop statistics**, not just the return. A rising training return with a rising timeout rate is the signature of a reward being farmed.
10. **Iterate.** The eight rewards in this post are one afternoon's iteration on one toy problem. Production reward functions are rewritten many times, and the teams that do it well treat the reward as code under test, with the canned-behaviour table as the test suite.

## 8. Reward design in the real world

The failures above are small versions of well-documented ones.

| Where | What was rewarded | What was learned | Fix |
|---|---|---|---|
| OpenAI, CoastRunners (2016) | Points in a boat-racing game, mostly from hitting targets | Driving in circles in a lagoon hitting respawning targets, never finishing the race, scoring 20 percent higher than humans | Reward the thing itself (race position), not the point proxy |
| DeepMind's catalogue of specification gaming (Krakovna et al.) | Dozens of cases: a robot hand pretending to grasp by occluding the camera, a Lego-stacking agent flipping the brick to put its "bottom" high, a simulated creature exploiting physics bugs | The agent satisfies the literal reward in a way the designer did not intend | Reward outcomes rather than appearances; adversarial review of the reward |
| RLHF for language models | A learned reward model trained on human preferences | Longer, more confident, more agreeable answers (sycophancy, verbosity), because those correlate with preference in the training data | KL penalty to the base model, length normalisation, reward model ensembles, preference data that penalises the proxies |
| YouTube recommendations | Watch time, as a proxy for value to the user | Clickbait and extreme content that maximises time without satisfaction; publicly acknowledged in 2019 | Added survey-based satisfaction and "responsibility" signals alongside watch time |
| Legged locomotion (ETH Zurich, Boston Dynamics, Unitree) | A weighted sum of ten to twenty terms: velocity tracking, torque, action smoothness, foot clearance, joint limits, base orientation | Each weight was found by watching the robot do something undesirable and penalising it; published reward tables are the record of that iteration | Explicit penalties on every undesired behaviour, the step-cost-plus-hole pattern at scale |
| OpenAI Five, Dota 2 | Win or loss, plus shaped rewards for gold, kills, objectives, with a "team spirit" weight annealed over training | Early agents optimised individual shaped rewards over team outcomes; the team-spirit weight was raised toward 1 to shift credit to the match result | Anneal shaping toward the sparse objective as learning progresses |
| AlphaChip | Negative weighted sum of wirelength, congestion and density | Weights tuned so that improvements in the proxy matched improvements in the downstream chip metrics measured by the real tools | Calibrate the proxy against the true metric before optimising it |
| Pricing and marketplaces | Short-term margin or conversion | Prices that maximise today's margin at the cost of retention; conversion bought with discounts that destroy margin | Reward that includes the long-term quantity you care about, or constraints that forbid buying the proxy |

The common thread is the one from section 6.5: a reward that pays for a correlate of success will be satisfied without success, by any optimiser strong enough to find the gap. The stronger the optimiser, the smaller the gap it needs. That is why reward design gets harder, not easier, as the algorithms improve, and why the procedure in section 7 is worth running before the first training job, not after the tenth.

## References

- Ng, Harada and Russell, *Policy invariance under reward transformations: theory and application to reward shaping* (1999).
- Amodei et al., *Concrete problems in AI safety* (2016). Reward hacking and the CoastRunners example.
- Krakovna et al., *Specification gaming: the flip side of AI ingenuity* (DeepMind blog, 2020) and the accompanying public list of examples.
- Skalse, Howe, Krasheninnikov and Krueger, *Defining and characterizing reward hacking* (2022).
- Gao, Schulman and Hilton, *Scaling laws for reward model overoptimization* (2023). Reward hacking in RLHF.
- Berner et al., *Dota 2 with large scale deep reinforcement learning* (2019). The shaped reward and team spirit.
- Rudin et al., *Learning to walk in minutes using massively parallel deep reinforcement learning* (2022). A fully listed locomotion reward.
- Sutton and Barto, *Reinforcement Learning: An Introduction*, section 17.4 on designing reward signals.
