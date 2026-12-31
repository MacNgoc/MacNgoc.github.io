---
title: "Sequential Recommendation: Markov Chains, GRU4Rec, Amazon's HRNN, SASRec and BERT4Rec"
date: 2026-12-31 21:05:00 +0100
categories: [Machine Learning, Recommender Systems]
tags: [recommender-systems, sequential-recommendation, transformers, rnn, deep-learning, pytorch]
description: "How sequential recommenders predict the next item: Markov chains, GRU4Rec, the hierarchical RNN behind Amazon Personalize, SASRec and BERT4Rec. Each algorithm step by step with worked examples, tested PyTorch code, when to use it, strengths, weaknesses, and who runs it."
math: true
mermaid: true
---

Someone who has just bought a phone wants a case. Someone who has just bought a case does not want a phone. A recommender that sees a user as an unordered bag of items cannot tell these two people apart. **Sequential recommenders** can: they read the history in order and predict the **next item**, the way a language model predicts the next word.

This post follows the [map of recommendation algorithms]({% post_url 2026-12-31-recommendation-systems-overview %}) and the post on [two-tower models]({% post_url 2026-12-31-two-tower-models %}). It covers the five models that matter, in the order they were invented, each one fixing a limit of the previous:

1. **Markov chains**: the baseline that only looks at the last item.
2. **GRU4Rec** (2015): a recurrent network that reads the whole session.
3. **HRNN** (2017, 2020): a hierarchy of recurrent networks that links a user's sessions. This is the model **Amazon** built its Personalize service on.
4. **SASRec** (2018): self-attention instead of recurrence. Today's default.
5. **BERT4Rec** (2019): bidirectional attention with masked items.

For each: the idea, the algorithm step by step, a worked example where one fits, how to use it, when to use it, strengths, weaknesses and who runs it. Then an experiment in PyTorch that compares them on data where order matters by construction.

The code was run before being pasted here, and the numbers quoted come from those runs.

## 1. The problem

### 1.1 Formulation

Each user (or anonymous visitor) has an ordered list of interactions $$S = (i_1, i_2, \dots, i_t)$$. The model must produce a score for every item of the catalogue as a candidate for position $$t+1$$:

$$
P(i_{t+1} = j \mid i_1, \dots, i_t)
$$

It is trained by sliding over historical sequences: given the first $$t$$ items, predict the item at $$t+1$$, for every $$t$$.

### 1.2 Sessions and histories

Two settings share the same models.

| | Session-based | Sequential (user-based) |
|---|---|---|
| Who | Anonymous visitor | Identified user |
| Sequence | One visit, 3 to 20 events | The whole history, tens to thousands of events |
| What is being captured | Current intent | Intent plus long-term taste |
| Typical place | E-commerce without login, news | Streaming, logged-in shopping, feeds |

A **session** is a run of events without a long pause; the usual cut is 30 minutes of inactivity. An identified user has a sequence of sessions, and section 4 is about how to connect them.

### 1.3 What order gives you

Three kinds of signal are invisible to matrix factorisation and visible to a sequence model:

- **Transitions**: phone, then case. Season 1, then season 2.
- **Recency**: the last five events say more about what the user wants *now* than the five hundred before.
- **Drift**: tastes change; a sequence model can follow.

And one thing comes for free: the model needs **no user ID**. It works from the second click of a visitor it has never seen, which solves the user cold-start problem that matrix factorisation cannot.

```mermaid
flowchart LR
    MC["Markov chain: last item only"] --> GRU["GRU4Rec: whole session, compressed in one state"]
    GRU --> HRNN["HRNN: sessions linked by a user-level state"]
    GRU --> SAS["SASRec: attention over all past items"]
    SAS --> BERT["BERT4Rec: attention in both directions"]
```

## 2. Markov chains

### The idea

Assume the next item depends only on the current one. Count, in the logs, how often item $$b$$ follows item $$a$$, and recommend the most frequent followers of the last item.

### Step by step

1. Go through every sequence and count each consecutive pair: $$n(a \to b)$$.
2. Normalise each row into transition probabilities:

   $$
   P(b \mid a) = \frac{n(a \to b)}{\sum_{b'} n(a \to b')}
   $$

3. At serving time, take the user's last item $$a$$ and return the items with the highest $$P(b \mid a)$$.
4. Back off to popularity when the last item has few or no observed followers.

### Worked example

Five sessions over four items: `A B C`, `A B D`, `A B C`, `C B A`, `A B C`.

| Transition | Count |
|---|---|
| A → B | 4 |
| B → C | 3 |
| B → D | 1 |
| B → A | 1 |
| C → B | 1 |

After B, the chain predicts C with probability 3/5, D and A with 1/5 each.

Now a new visitor has seen `C B`. The chain looks at B alone and answers C, an item the visitor has **just seen**. The only session in the data that started with `C B` continued with A. The information was in the item before last, and a first-order chain cannot use it. Raising the order (conditioning on the last two items) fixes this case and multiplies the number of parameters by the catalogue size, so the counts become hopelessly sparse.

### How to use it

A sparse matrix of counts, or a SQL query with a window function. The item-to-item co-occurrence table of the [overview]({% post_url 2026-12-31-recommendation-systems-overview %}) restricted to consecutive events is the same object. **FPMC** (Rendle et al., 2010) factorises the transition matrix and adds a user term, so that unseen transitions get a score.

### When to use it

- As the baseline of any sequential project. It is embarrassingly strong on short sessions.
- "What to watch next", "frequently bought after".

### Strengths

- No training, exact, updated by incrementing a counter.
- Fully explainable.

### Weaknesses

- One item of memory.
- No generalisation: a transition never observed has probability zero.
- Storage grows with the square of the catalogue, though in practice the matrix is very sparse.

### Who uses it

Almost everyone, under the name "next item" or "bought after" tables. It is the sequential cousin of Amazon's item-to-item collaborative filtering.

## 3. GRU4Rec

### The idea

Replace the single item of memory by a **hidden state** $$h_t$$, a vector that a recurrent network updates after each event and that summarises everything seen so far in the session. Hidasi et al. (2015) showed that a GRU trained with a ranking loss beat item-kNN on session data, and started the field of neural session-based recommendation.

### The GRU cell

A gated recurrent unit decides, at each step, how much of its memory to keep and how much to overwrite. With $$x_t$$ the embedding of the current item and $$h_{t-1}$$ the previous state:

$$
\begin{aligned}
z_t &= \sigma(W_z x_t + U_z h_{t-1}) && \text{update gate: how much to change} \\
r_t &= \sigma(W_r x_t + U_r h_{t-1}) && \text{reset gate: how much of the past to use} \\
\tilde{h}_t &= \tanh(W x_t + U (r_t \odot h_{t-1})) && \text{candidate state} \\
h_t &= (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t && \text{new state}
\end{aligned}
$$

### Worked example: one GRU step

One dimension, to see the gates move. State $$h_{t-1} = 0.5$$, input $$x_t = 1$$, weights $$W_z = U_z = 0.5$$, $$W_r = 1$$, $$U_r = -1$$, $$W = U = 1$$.

- Update gate: $$z = \sigma(0.5 + 0.25) = 0.679$$.
- Reset gate: $$r = \sigma(1 - 0.5) = 0.622$$.
- Candidate: $$\tilde{h} = \tanh(1 + 0.622 \times 0.5) = \tanh(1.311) = 0.865$$.
- New state: $$h = 0.321 \times 0.5 + 0.679 \times 0.865 = 0.748$$.

The state moved two thirds of the way from its old value toward the candidate. An item that matters opens the update gate; an item that does not (an accidental click) can leave it nearly closed, and the memory passes through untouched. A Markov chain has no such choice.

### Step by step

1. **Cut the logs into sessions** and drop sessions with a single event.
2. **Embed** the current item, feed it to the GRU, get $$h_t$$.
3. **Score** every item: $$\hat{r}_{t,j} = h_t^\top e_j$$ (plus a bias), where $$e_j$$ is an output embedding of item $$j$$.
4. **Build batches session-parallel.** Put the first events of $$B$$ sessions side by side; the targets are their second events. Advance all sessions by one step. When a session ends, the next unused session takes its slot and that slot's hidden state is reset to zero.
5. **Sample negatives from the batch**: for each session in the batch, the targets of the other sessions are its negatives. As in [two-tower training]({% post_url 2026-12-31-two-tower-models %}), this samples in proportion to popularity.
6. **Apply a ranking loss.** The original paper used BPR and a variant called TOP1; the 2018 follow-up introduced BPR-max, which weights each negative by its softmax score so that only the hard ones count, and adds extra sampled negatives. The follow-up reported large gains from those two changes alone.
7. **Serve statefully**: keep $$h_t$$ per active session, update it with one GRU step at each click, score, return the top $$K$$.

### How to use it

- Libraries: the authors' own `GRU4Rec` code (Theano, with official PyTorch and TensorFlow ports), `RecBole`, Transformers4Rec.
- Knobs: hidden size (100 to 500), the loss (BPR-max or cross-entropy), number of extra negatives, dropout, learning rate. The loss and the negatives matter more than the size.

### When to use it

- Anonymous, short sessions.
- When you want a neural sequence model that is cheap to serve incrementally: one GRU step per event, constant time whatever the session length.

### Strengths

- Uses the whole session, in order.
- Constant-time, constant-memory update per event: ideal for real-time serving.
- Works without any user identity.

### Weaknesses

- The whole past is squeezed into one vector, and old events fade.
- Training is sequential over time steps, slower than attention on GPUs.
- Forgets the user between sessions. That is the next section.
- Results depend heavily on implementation details; many published comparisons used weakened reimplementations, as the original author later documented.

### Who uses it

- **Gravity R&D**, a recommendation vendor, where it was developed and deployed for e-commerce and video clients.
- **YouTube** published a recurrent recommender with contextual features (Beutel et al., 2018, *Latent Cross*).
- **Spotify** published a recurrent model of listening sessions (CoSeRNN, Hansen et al., 2020).

## 4. HRNN: the model behind Amazon Personalize

A note on what "the one Amazon uses" refers to. Amazon's retail site is famous for item-to-item collaborative filtering, which is not a sequential model. The sequential model associated with Amazon is the **hierarchical recurrent neural network**: it is the algorithm AWS shipped in **Amazon Personalize**, the managed service that exposes Amazon's recommendation technology, and the subject of an Amazon paper that won the best applied paper award at KDD 2020. (Separately, the "Amazon reviews" data sets appear in almost every sequential recommendation paper, including SASRec's, but that is about the benchmark, not the model in production.)

### The idea

GRU4Rec treats each session as if it came from a stranger. For a logged-in user that wastes everything known from earlier visits. Quadrana et al. (2017) added a second recurrent network **above** the first:

- a **session-level GRU** reads the items of the current session, exactly like GRU4Rec;
- a **user-level GRU** reads the *sessions* of the user, one step per session, and carries the long-term state from one visit to the next.

```mermaid
flowchart LR
    subgraph S1[Session 1]
      a1[item] --> a2[item] --> a3[item]
    end
    subgraph S2[Session 2]
      b1[item] --> b2[item]
    end
    subgraph S3[Session 3]
      c1[item] --> c2[item] --> c3[item]
    end
    a3 -- final session state --> U1[User GRU step 1]
    U1 -- initialises --> b1
    b2 -- final session state --> U2[User GRU step 2]
    U1 --> U2
    U2 -- initialises --> c1
```

### Step by step

1. **Group events by user, then by session**, in chronological order.
2. **Within a session**, run the session GRU over the items, producing a state $$s_t$$ after each one. Score the next item as in GRU4Rec: $$\hat{r}_{t,j} = s_t^\top e_j$$.
3. **At the end of session $$m$$**, feed the final session state $$s^{(m)}_\text{last}$$ to the user GRU, which updates the user state:

   $$
   c_m = \text{GRU}_\text{user}\left( s^{(m)}_\text{last}, \; c_{m-1} \right)
   $$

4. **At the start of session $$m+1$$**, initialise the session GRU from the user state instead of from zero:

   $$
   s^{(m+1)}_0 = \tanh(W_\text{init} \, c_m + b_\text{init})
   $$

   In a second variant, $$c_m$$ is also fed as an extra input at every step of the session, so that the long-term taste is not forgotten as the session gets long.

5. **Train** with user-parallel mini-batches (the same trick as session-parallel, with users in the slots and the user state carried across session boundaries) and a ranking loss.
6. **Serve**: store two small vectors per user, the user state and the current session state. Each event costs one session GRU step; each session end costs one user GRU step.

For a brand-new or anonymous user, the user state is zero and the model **is** GRU4Rec. That is the appeal: one model covers both cases.

### What Amazon added

The Amazon paper, *Temporal-Contextual Recommendation in Real-Time* (Ma, Narayanaswamy, Lin and Ding, KDD 2020), describes the production version, called **HRNN-meta**. At the level of detail the paper and the AWS documentation give:

- **Metadata.** Item features (category, price, text) and user or context features (device, location) enter the network next to the item ID. For a new item, the features give the model something to work with; this is the basis of the cold-start variant.
- **Time.** The gaps between events are used as a signal, so that the model can tell an action taken ten seconds after the previous one from one taken three weeks later, instead of relying on a fixed 30-minute session cut.
- **Large catalogues.** Training uses sampled negatives rather than a full softmax, so that it scales to catalogues of millions of items.
- **Real time.** Recommendations are updated from the events of the current session as they arrive, without retraining: the recurrent state is advanced one event at a time.
- **A black box that must work for everyone.** The service is used by customers in retail, media and other sectors who do not tune it, so the paper puts weight on robust defaults and automatic hyperparameter search.

In Amazon Personalize this appeared as a family of recipes: `HRNN`, `HRNN-Metadata` (with features) and `HRNN-Coldstart` (with exploration of new items), later folded into the `User-Personalization` recipe. AWS has since introduced `User-Personalization-v2`, which its documentation describes as based on a **transformer** architecture: the same move from recurrence to attention that the next section describes.

### How to use it

- As a service: Amazon Personalize. You provide an interactions data set (user ID, item ID, timestamp, optional event type), optional item and user metadata, choose the recipe, and call an API for recommendations; events sent in real time update the recommendations within the session.
- Yourself: the authors' `hgru4rec` code, or a GRU4Rec implementation extended with the user-level GRU. It is two `nn.GRUCell` and some bookkeeping at session boundaries.
- Knobs: the session cut, hidden sizes of the two levels, whether the user state is only an initialisation or an input at each step, plus all of GRU4Rec's.

### When to use it

- Logged-in users who come back in distinct visits: retail, media, travel.
- When both the short-term intent and the long-term taste matter, and the first should dominate.
- When a mix of known and anonymous visitors must be served by one model.

### Strengths

- Models intent and taste at two time scales, explicitly.
- Degrades gracefully to a session model for unknown users.
- Cheap, incremental, real-time serving.
- With metadata, handles new items.

### Weaknesses

- Inherits the limits of recurrent networks: sequential training, a fixed-size state that blurs long histories.
- The session cut is a hand-made hyperparameter (unless time gaps are modelled directly, as Amazon did).
- More state to manage in serving than a stateless model.
- Largely overtaken in accuracy by attention models, which is why Amazon itself moved on.

### Who uses it

- **Amazon**, in Amazon Personalize, and through it the service's customers.
- The hierarchical idea (short-term and long-term encoders) is everywhere in later models, with attention replacing the two GRUs.

## 5. SASRec

### The idea

A recurrent network passes information from the first item to the last through every step in between, and loses some at each one. **Self-attention** removes the chain: to compute the state after item $$t$$, the model looks **directly** at every earlier item and decides how much weight each deserves. Kang and McAuley (2018) applied the transformer decoder to recommendation and called it SASRec, for self-attentive sequential recommendation. It is the model most systems start from today.

### Self-attention in one paragraph

Each position $$t$$ holds a vector $$x_t$$. It emits a **query** $$q_t = W_Q x_t$$, and every position $$s$$ emits a **key** $$k_s = W_K x_s$$ and a **value** $$v_s = W_V x_s$$. The attention weight of $$t$$ on $$s$$ is the softmax of the query-key dot products, restricted to the past:

$$
\alpha_{t,s} = \frac{\exp(q_t^\top k_s / \sqrt{d})}{\sum_{s' \le t} \exp(q_t^\top k_{s'} / \sqrt{d})}, \qquad \text{output}_t = \sum_{s \le t} \alpha_{t,s} \, v_s
$$

The restriction $$s \le t$$ is the **causal mask**. Without it, the model would see the item it is supposed to predict.

### Worked example: one attention step

A history of three items with two-dimensional embeddings, and for simplicity $$W_Q = W_K = W_V = I$$.

| Position | Item | Embedding |
|---|---|---|
| 1 | phone | (1, 0) |
| 2 | case | (0, 1) |
| 3 | charger | (1, 1) |

At position 3, the scores against positions 1, 2, 3 are the dot products divided by $$\sqrt{2}$$: 0.707, 0.707, 1.414. The softmax gives the weights

$$
\alpha_3 = (0.248, \; 0.248, \; 0.503)
$$

and the output is $$0.248 \cdot (1,0) + 0.248 \cdot (0,1) + 0.503 \cdot (1,1) = (0.752, 0.752)$$.

At position 2, the mask hides position 3. The scores are 0 and 0.707, the weights (0.33, 0.67), the output (0.33, 0.67).

Two things to notice. Every position is one step away from every earlier one, however long the sequence. And nothing in the computation depends on *where* an item sits: swap the phone and the case and position 3 gets the same output. Attention is blind to order by itself, which is why the next step exists.

### Step by step

1. **Prepare sequences.** Keep each user's last $$n$$ items (50 to 200). Pad shorter histories on the left with a padding ID.
2. **Embed** each item, and **add a learned position embedding**: $$x_t = e_{i_t} + p_t$$. This is what gives the model access to order.
3. **Apply $$b$$ blocks** (two is usual). Each block is:
   - causal self-attention,
   - a two-layer feed-forward network applied to each position,
   - a residual connection, layer normalisation and dropout around both.
4. **Read the output** $$h_t$$ at each position: the state of the user after $$t$$ items.
5. **Score** candidate $$j$$ by $$h_t^\top e_j$$, with the **same** item embedding table as the input. Sharing the table halves the parameters and helps a lot.
6. **Train on every position at once.** For a sequence of length $$n$$ the model makes $$n$$ predictions in one pass: at position $$t$$ the target is item $$t+1$$. The original loss is a binary cross-entropy with **one** random negative per position; replacing it with a softmax cross-entropy over the whole catalogue, or over a few hundred sampled negatives, is the single most effective improvement (see section 8).
7. **Serve.** Run the model on the user's recent sequence, take the output at the last position, and retrieve the top $$K$$ items by dot product, exhaustively or through an ANN index. SASRec is a [two-tower model]({% post_url 2026-12-31-two-tower-models %}) whose user tower is a transformer and whose item tower is an embedding lookup.

### How to use it

- Libraries: `RecBole` (SASRec and thirty other sequential models under one evaluation protocol), Transformers4Rec, the original TensorFlow code and its widely used PyTorch port.
- Knobs: maximum length $$n$$, dimension (50 to 256), number of blocks (2), heads (1 to 4), dropout (0.2 to 0.5 on sparse data), and above all the loss and the number of negatives.
- Features: add category, event type (view, cart, purchase) and bucketed time gaps as extra embeddings summed or concatenated with the item embedding.

### When to use it

- The default choice for next-item prediction, for sessions and for user histories.
- As the user encoder of a retrieval model.
- When the history is long enough (ten events or more) for attention to have something to choose from.

### Strengths

- Direct access to any past item; no fading memory.
- Trains in parallel over positions, several times faster than an RNN on a GPU.
- The attention weights adapt to the data: on sparse data the model attends mostly to the last few items, on dense data it reaches further back, as the original paper observed.
- Simple, with many good implementations.

### Weaknesses

- Cost grows with the square of the sequence length. Histories of thousands of events need truncation or a retrieval step that picks the relevant part of the past.
- Stateless: the whole window is re-encoded at each request, where a GRU does one step. Caching helps.
- The original training recipe (one negative, binary loss) underperforms badly, and much of the literature compared against that weak version.
- No user embedding: a user with a very short history gets little personalisation.

### Who uses it

- **Alibaba**: the Behaviour Sequence Transformer (BST, 2019) puts a transformer over the user's click sequence inside the Taobao ranking model.
- **Pinterest**: PinnerFormer (2022) trains a transformer over a user's actions to produce a long-term user embedding; TransAct (2023) encodes the real-time action sequence inside the home feed ranker.
- **Amazon**: the transformer-based recipes of Amazon Personalize, mentioned above.
- Most large platforms now have a self-attention block over the recent history somewhere in retrieval or ranking.

## 6. BERT4Rec

### The idea

SASRec reads left to right. Sun et al. (2019, Alibaba) argued that a user's history is not as strictly ordered as a sentence, and that each item should be understood from **both** its past and its future. They borrowed BERT's training task: hide some items at random and ask the model to recover them from everything around.

### Step by step

1. Take a user sequence and **replace a random share of the items** (15 to 60 percent depending on the data set) with a special `[MASK]` token.
2. Embed items and positions, and apply transformer blocks **without the causal mask**: every position sees the whole sequence.
3. At each masked position, predict the original item with a **softmax over the catalogue**.
4. Repeat with a different random mask at each epoch, so one sequence yields many training examples.
5. **At inference**, append a `[MASK]` token at the end of the history and read the prediction at that position.

### How to use it

`RecBole` or the authors' code. The knobs are SASRec's plus the masking proportion. Budget more training time: each pass only learns from the masked positions.

### When to use it

- Dense data sets with long histories where strict order matters less: films, music.
- When the representation of items or users is the goal (as pretrained embeddings) rather than next-item accuracy alone.

### Strengths

- Each item is encoded with two-sided context.
- Random masking is a strong data augmentation.
- The full softmax loss it was published with is a good loss.

### Weaknesses

- **A mismatch between training and use**: the model is trained to fill holes in the middle and used to predict the end.
- Learns from a fraction of the positions per pass, so it needs several times more training than SASRec; replication studies found that many papers undertrained it and that reported results vary widely (Petrov and Macdonald, 2022).
- When SASRec is given the same softmax loss, it matches or beats BERT4Rec at a fraction of the training time (Klenitskiy and Vasilev, 2023). The advantage in the original paper came largely from the loss, not from bidirectionality.
- Full softmax does not scale to catalogues of millions without sampling.

### Who uses it

- Proposed by researchers at **Alibaba**. In production, the left-to-right family is far more common, because it matches the serving task and trains faster.

## 7. Experiment

### 7.1 Data where order matters by construction

To compare the models on something they should be able to tell apart, generate sequences with a known rule.

- 200 items in 10 categories of 20. Inside a category, popularity follows a power law.
- Each user has 3 favourite categories.
- The category of the next item is chosen as follows: with probability 0.7, by a fixed table that depends on the categories of **the previous two** items; with probability 0.2, one of the user's favourites; with probability 0.1, at random.
- 10 000 users, 31 items each. The last item is held out for the test.

A model that only sees the last item can use half of the rule's input. A model that sees the last two, in order, can use all of it. A model that sees the whole history can also pick up the favourites.

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

def make_data(seed=0, n_users=10000, n_cat=10, per_cat=20, T=31):
    rng = np.random.default_rng(seed)
    n_items = n_cat * per_cat
    rule = rng.integers(0, n_cat, size=(n_cat, n_cat))            # next category given the previous two
    w = 1.0 / np.arange(1, per_cat + 1); w /= w.sum()             # popularity inside a category
    seqs = np.zeros((n_users, T), dtype=np.int64)
    for u in range(n_users):
        fav = rng.choice(n_cat, size=3, replace=False)
        c = list(rng.choice(fav, size=2))
        for t in range(2, T):
            r = rng.random()
            c.append(rule[c[-2], c[-1]] if r < 0.7 else rng.choice(fav) if r < 0.9 else rng.integers(n_cat))
        seqs[u] = np.array(c) * per_cat + rng.choice(per_cat, size=T, p=w)
    return seqs, n_items
```

The models never see the categories, only item IDs. They have to discover the grouping from co-occurrence.

### 7.2 The models

A GRU recommender and SASRec, each in a few lines. Both share the item embedding between input and output and return, for every position, a score for every item.

```python
class GRURec(nn.Module):
    def __init__(self, n_items, d=64):
        super().__init__()
        self.emb = nn.Embedding(n_items, d); nn.init.normal_(self.emb.weight, std=0.1)
        self.gru = nn.GRU(d, d, batch_first=True)
    def forward(self, x):                       # x: (B, L) item ids
        h, _ = self.gru(self.emb(x))            # (B, L, d): state after each item
        return h @ self.emb.weight.T            # (B, L, n_items): score of every item as the next one

class SASRec(nn.Module):
    def __init__(self, n_items, L, d=64, blocks=2, heads=1, p=0.1, use_pos=True):
        super().__init__()
        self.emb, self.pos, self.use_pos = nn.Embedding(n_items, d), nn.Embedding(L, d), use_pos
        nn.init.normal_(self.emb.weight, std=0.1); nn.init.normal_(self.pos.weight, std=0.1)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, p, batch_first=True, norm_first=True)
        self.enc, self.norm, self.drop = nn.TransformerEncoder(layer, blocks), nn.LayerNorm(d), nn.Dropout(p)
    def forward(self, x):
        L = x.shape[1]
        h = self.emb(x)
        if self.use_pos: h = h + self.pos(torch.arange(L))
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)   # True = not allowed to look
        h = self.norm(self.enc(self.drop(h), mask=causal))
        return h @ self.emb.weight.T
```

PyTorch calls the block `TransformerEncoderLayer`; with the causal mask it is the decoder-style block SASRec uses. The `use_pos` switch is there for an ablation.

### 7.3 Training and evaluation

Both models are trained the same way: predict the next item at every position, with a softmax cross-entropy over the full catalogue. This is not the original recipe of either paper (ranking loss with in-batch negatives for GRU4Rec, binary loss with one negative for SASRec); it is the recipe that later work found to be better for both, and using the same one isolates the effect of the architecture.

```python
def fit(model, seqs, epochs=20, bs=256, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X = torch.tensor(seqs[:, :-1])                                   # the last item is kept for the test
    for ep in range(epochs):
        model.train()
        for idx in torch.randperm(len(X)).split(bs):
            x = X[idx]
            logits = model(x[:, :-1])                                # predict item t+1 at every position t
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return model(X[:, 1:])[:, -1].numpy()                        # scores for the held-out item

def metrics(scores, target, k=10):
    rank = (scores > scores[np.arange(len(target)), target][:, None]).sum(1)
    return (rank < k).mean(), np.where(rank < k, 1 / np.log2(rank + 2), 0).mean()
```

The baselines are a popularity list and a first-order Markov chain with a popularity back-off:

```python
seqs, n = make_data(seed); tr, target = seqs[:, :-1], seqs[:, -1]
pop = np.bincount(tr.ravel(), minlength=n).astype(float)
trans = np.zeros((n, n)); np.add.at(trans, (tr[:, :-1].ravel(), tr[:, 1:].ravel()), 1)
markov_scores = trans[tr[:, -1]] + 1e-3 * pop / pop.sum()
```

Metrics are computed against the **full catalogue**, not against sampled negatives.

### 7.4 Results

Average of three seeds, 20 epochs on a laptop CPU.

| Model | What it can see | HR@10 | NDCG@10 |
|---|---|---|---|
| Popularity | Nothing | 0.286 | 0.144 |
| Markov chain | The last item | 0.363 | 0.203 |
| SASRec without position embeddings | All past items, as a bag | 0.431 | 0.258 |
| GRU | All past items, in order | 0.579 | 0.374 |
| SASRec | All past items, in order | **0.595** | **0.381** |

HR@10 is the share of users whose held-out item is in the top 10. Given how the data is generated, a model that knew the rule perfectly would reach about 0.6: the rule fixes the category 70 percent of the time, and the ten most popular items of a category of twenty cover 81 percent of its draws.

**Order is worth 23 points here.** The Markov chain sees one of the two categories the rule depends on and stops at 0.363. The two models that read the sequence in order reach 0.58 to 0.60, close to the ceiling, without ever being told that categories exist.

**The GRU and SASRec are level.** The gap of 0.016 is within what three seeds can resolve. On sequences of 30 items with a dependency two steps back, a recurrent state is enough, and this is consistent with the replication studies: once the loss is the same, the architecture is a second-order choice. Attention earns its place on longer histories, where the relevant event can be hundreds of steps back, and on GPUs, where it trains in parallel.

**Without positions, attention is a bag of items.** Removing the position embeddings costs SASRec 16 points and brings it most of the way down to the Markov chain. It still beats it because it sees the whole history and can learn the user's favourite categories, but it can no longer tell which item was last and which was the one before, which is exactly what the rule needs. This ablation is also a useful diagnostic on real data: if removing the positions costs nothing, order does not matter for your users, and a simpler model will do.

**Cost.** On the same CPU, the GRU trained in about 30 seconds and SASRec in about 80. On short sequences without a GPU, recurrence is the cheaper option.

## 8. What matters more than the architecture

The field's own replication studies point at the same few things.

**The loss and the negatives.** One random negative per positive, as in the original SASRec, gives a weak training signal: the random item is almost always trivially wrong. A softmax over the full catalogue when it is small enough, or over hundreds of sampled negatives with the logQ correction described in the [two-tower post]({% post_url 2026-12-31-two-tower-models %}) when it is not, changes results far more than switching between GRU, SASRec and BERT4Rec.

**The evaluation protocol.** Many papers rank the true item against 100 random negatives. Krichene and Rendle (2020) showed that this can reverse the order of models compared with ranking against the full catalogue. Evaluate on everything. Split by **time**, not by leaving out each user's last item regardless of date, which lets the model train on events that happen after the test event of another user.

**The baselines.** Tuned item-kNN on the last item, a Markov chain, and session-kNN methods are competitive with neural models on many session data sets (Ludewig and Jannach, 2018). Run them first.

**Sequence construction.** What is an event (view, cart, purchase)? Are repeated items kept? How long is the window? Are sessions cut? These choices move the metrics as much as the model.

**Features in the sequence.** Event type and time gap are cheap to add and usually worth it: a purchase is not a view, and a click from last year is not a click from a minute ago.

**Serving.** A recurrent model updates in one step per event; a transformer re-encodes the window. Either way, the gain of a sequential model comes from being **fresh**: if the click of ten seconds ago is not in the input, most of the benefit is gone. The real-time event pipeline is the hard part of the project.

## 9. Side by side

| | Markov chain | GRU4Rec | HRNN | SASRec | BERT4Rec |
|---|---|---|---|---|---|
| Memory | Last item | Session, one vector | Session and user, two vectors | Last $$n$$ items, direct access | Last $$n$$ items, both directions |
| Training | Counting | Sequential in time | Sequential in time | Parallel over positions | Parallel, masked positions only |
| Cost per request | A lookup | One GRU step | One GRU step | Re-encode the window | Re-encode the window |
| Needs user identity | No | No | Optional | No | No |
| Long-term taste | No | No | Yes | If the window is long | If the window is long |
| Typical use | Baseline, "next" tables | Anonymous sessions, real time | Returning users, managed service | Default choice | Dense data, representation learning |

### Choosing

| Your situation | Start with |
|---|---|
| First sequential model, any data | Markov chain and item-kNN on the last item |
| Anonymous sessions, short | GRU4Rec or SASRec with a short window |
| Logged-in users with distinct visits, no ML team | Amazon Personalize |
| Logged-in users, own stack | SASRec with a softmax loss, as retrieval tower or as a sequence feature of the ranker |
| Histories of thousands of events | SASRec on the recent window, plus an offline long-term user embedding |
| Order does not seem to matter in your data | Matrix factorisation; check with the no-position ablation |

### When a sequential model is the wrong tool

- Consumption is not ordered in any meaningful way (a recipe site, a reference catalogue).
- Users have two or three events in total: there is no sequence to read.
- You cannot get recent events into the model at serving time.

## References

- Rendle, Freudenthaler, Schmidt-Thieme. *Factorizing Personalized Markov Chains for Next-Basket Recommendation*. WWW, 2010.
- Hidasi, Karatzoglou, Baltrunas, Tikk. *Session-based Recommendations with Recurrent Neural Networks*. ICLR, 2016.
- Hidasi, Karatzoglou. *Recurrent Neural Networks with Top-k Gains for Session-based Recommendations*. CIKM, 2018.
- Quadrana, Karatzoglou, Hidasi, Cremonesi. *Personalizing Session-based Recommendations with Hierarchical Recurrent Neural Networks*. RecSys, 2017.
- Ma, Narayanaswamy, Lin, Ding. *Temporal-Contextual Recommendation in Real-Time*. KDD, 2020.
- Kang, McAuley. *Self-Attentive Sequential Recommendation*. ICDM, 2018.
- Sun et al. *BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer*. CIKM, 2019.
- Chen et al. *Behavior Sequence Transformer for E-commerce Recommendation in Alibaba*. 2019.
- Pancha et al. *PinnerFormer: Sequence Modeling for User Representation at Pinterest*. KDD, 2022.
- Ludewig, Jannach. *Evaluation of Session-based Recommendation Algorithms*. UMUAI, 2018.
- Krichene, Rendle. *On Sampled Metrics for Item Recommendation*. KDD, 2020.
- Petrov, Macdonald. *A Systematic Review and Replicability Study of BERT4Rec for Sequential Recommendation*. RecSys, 2022.
- Klenitskiy, Vasilev. *Turning Dross Into Gold Loss: is BERT4Rec really better than SASRec?* RecSys, 2023.
