---
title: "Two-Tower Models: Retrieval for Recommendation, Step by Step"
date: 2026-12-31 21:00:00 +0100
categories: [Machine Learning, Recommender Systems]
tags: [recommender-systems, two-tower, retrieval, embeddings, deep-learning, pytorch]
description: "How two-tower retrieval models work: the architecture, in-batch negatives, the sampling-bias correction, hard negatives, approximate nearest neighbour serving, tested PyTorch code on synthetic data, and the companies that run them."
math: true
mermaid: true
---

In the [map of recommendation algorithms]({% post_url 2026-12-31-recommendation-systems-overview %}) the two-tower model got one section. It deserves a post of its own, because it is the standard **retrieval** model of large recommender and search systems, and because most of what makes it work is not in the architecture diagram.

This post covers:

1. why the model has this shape,
2. the architecture,
3. the training loss, with a worked example,
4. the sampling-bias correction, which decides whether the model beats a popularity list,
5. negative sampling,
6. the full algorithm step by step,
7. PyTorch code and an experiment,
8. serving with approximate nearest neighbour search,
9. evaluation, pitfalls and variants,
10. who uses it, when to use it, strengths and weaknesses.

The code was run before being pasted here, and the numbers quoted come from those runs.

## 1. Why two towers

A recommender has to pick a few hundred candidates out of millions of items in a few milliseconds. A model that takes the user and one item as a joint input and returns a score (a GBDT ranker, a deep CTR model) would have to run once per item: millions of forward passes per request. That is out of the question.

The way out is to **constrain the form of the score**:

$$
s(u, i) = f_\theta(\text{user}, \text{context})^\top \, g_\phi(\text{item})
$$

The user side and the item side are computed **separately** and only meet in a dot product. Two consequences follow.

- All the item vectors $$g_\phi(\text{item})$$ can be computed **offline**, once, and stored in an index.
- Finding the best items for a user is then a **maximum inner product search**: given a query vector, find the stored vectors with the largest dot product. There are data structures that do this approximately in sub-linear time.

Matrix factorisation already has this form: $$s(u,i) = p_u^\top q_i$$, where $$p_u$$ and $$q_i$$ are rows of two lookup tables. A two-tower model is matrix factorisation in which each lookup table is replaced by a **neural network over features**. That one change brings three things matrix factorisation cannot do:

| | Matrix factorisation | Two-tower |
|---|---|---|
| New item, never interacted with | No vector | Vector from its content features |
| New user | No vector | Vector from context, or from the first few actions |
| Context (time, device, query, page) | Not usable | Input of the user tower |
| User history | Implicit in the ID | Explicit input, updated in real time |

```mermaid
flowchart TD
    subgraph UT[User tower, runs online at each request]
      UF["User ID, history, context"] --> UE[Embeddings and pooling] --> UM[MLP] --> UV["User vector u"]
    end
    subgraph IT[Item tower, runs offline for all items]
      IF["Item ID, category, text and image embeddings"] --> IE[Embeddings] --> IM[MLP] --> IV["Item vector v"]
    end
    UV --> DOT["Score = u . v"]
    IV --> DOT
    IV --> IDX[(ANN index)]
    UV -. query .-> IDX
    IDX --> TOPK[Top K candidates to the ranker]
```

## 2. The architecture

### 2.1 The user tower

Inputs, typically:

- **User ID**, through an embedding table (hashed if there are too many users).
- **History**: the IDs of the last $$n$$ items the user interacted with. Each is embedded, and the list is pooled into one vector. The pooling goes from a plain mean (YouTube 2016) to a transformer over the sequence (see the post on [sequential models]({% post_url 2026-12-31-sequential-recommendation-models %})).
- **Context**: country, device, hour of day, the page the request comes from. In search, the query text.
- **Dense features**: account age, activity counts, usually log-scaled.

Everything is concatenated and passed through a small MLP, two or three layers, ending in a vector of 32 to 256 dimensions.

### 2.2 The item tower

- **Item ID** embedding, which captures everything collaborative about the item.
- **Categorical attributes**: category, brand, creator, language.
- **Content embeddings** from pretrained text, image or audio encoders.
- **Dense features**: price, age of the item.

Same structure: concatenate, MLP, output vector of the same dimension as the user's.

### 2.3 The meeting point

The output vectors are usually **L2-normalised**, so the dot product is a cosine in $$[-1, 1]$$, and divided by a **temperature** $$\tau$$:

$$
s(u, i) = \frac{u^\top v_i}{\tau}, \qquad \lVert u \rVert = \lVert v_i \rVert = 1
$$

Normalisation stabilises training and makes the index simpler (inner product and cosine coincide). The temperature restores the dynamic range that normalisation removed: with $$\tau = 0.05$$ the scores span $$[-20, 20]$$, enough for a sharp softmax. $$\tau$$ is one of the two or three hyperparameters that really matter.

The two towers **do not share parameters** in recommendation, because users and items are different kinds of objects. The one exception is the item embedding table, which is often shared between the item tower and the history input of the user tower.

## 3. Training

### 3.1 The data

Each training example is a **positive pair**: a user (with the context and history *at that moment*) and an item they engaged with. What counts as engagement is a product decision: a click, a watch longer than 30 seconds, an add to cart, a purchase. Stronger signals give better recommendations and less data.

There are no explicit negatives. The model has to learn what the user did *not* want from what they did, which is the central difficulty of the method.

### 3.2 The softmax over the catalogue

The natural objective is a classification over all items: given the user, the probability of the positive item is

$$
P(i \mid u) = \frac{\exp(s(u, i))}{\sum_{j \in \text{catalogue}} \exp(s(u, j))}
$$

and we maximise its log. The sum over millions of items is too expensive to compute at each step, so it is approximated with a **sample** of negatives.

### 3.3 In-batch negatives

The cheapest sample is already in memory. Take a batch of $$B$$ positive pairs $$(u_1, i_1), \dots, (u_B, i_B)$$. Compute the $$B$$ user vectors and the $$B$$ item vectors, then all $$B \times B$$ scores with one matrix product. For user $$u_b$$, item $$i_b$$ is the positive and the $$B - 1$$ other items of the batch are the negatives:

$$
\mathcal{L} = -\frac{1}{B} \sum_{b=1}^{B} \log \frac{\exp(s(u_b, i_b))}{\sum_{b'=1}^{B} \exp(s(u_b, i_{b'}))}
$$

This is a cross-entropy on the score matrix where the correct class of row $$b$$ is column $$b$$. The item tower runs $$B$$ times and yields $$B^2$$ training signals. That efficiency is why everybody uses it.

### 3.4 Worked example

A batch of three pairs, with two-dimensional unit vectors.

| Pair | User vector | Item vector |
|---|---|---|
| 1 | (1, 0) | (0.8, 0.6) |
| 2 | (0, 1) | (0, 1) |
| 3 | (0.6, 0.8) | (1, 0) |

The score matrix $$U V^\top$$, positives on the diagonal:

| | Item 1 | Item 2 | Item 3 |
|---|---|---|---|
| **User 1** | **0.80** | 0.00 | 1.00 |
| **User 2** | 0.60 | **1.00** | 0.00 |
| **User 3** | 0.96 | 0.80 | **0.60** |

With $$\tau = 1$$, the softmax of each row gives the positive a probability of 0.37, 0.49 and 0.27. The loss is the mean of the negative logs: $$(0.98 + 0.71 + 1.30) / 3 = 1.00$$. Barely better than the $$\ln 3 = 1.10$$ of a uniform guess: on a cosine scale all scores are too close for the softmax to tell them apart.

With $$\tau = 0.1$$ the scores are multiplied by 10 and the picture sharpens:

| | P(positive) | Loss |
|---|---|---|
| User 1 | 0.119 | 2.13 |
| User 2 | 0.982 | 0.02 |
| User 3 | 0.022 | 3.81 |

User 2 is solved and contributes almost no gradient. User 1 is penalised because item 3 scores 1.00 against 0.80 for the positive: item 3 is a **hard negative** for user 1, and nearly all of that row's gradient goes into pushing item 3 away and pulling item 1 closer. User 3 is badly wrong and dominates the batch. A low temperature concentrates learning on the mistakes; too low, and it concentrates on label noise.

## 4. The sampling bias, and its correction

This section is the difference between a two-tower model that works and one that loses to a popularity list.

### 4.1 The problem

In-batch negatives are not a uniform sample of the catalogue. An item appears in a batch every time someone interacts with it, so items are sampled **in proportion to their popularity**. A blockbuster is the positive of a few rows and the negative of every other row in thousands of batches. It is pushed down far more often than a niche item, for no reason other than being popular.

Formally, if negatives are drawn from a distribution $$Q$$, the sampled softmax does not learn $$\log P(i \mid u)$$. It converges toward

$$
s(u, i) \approx \log P(i \mid u) - \log Q(i) + \text{const}
$$

With $$Q$$ proportional to popularity, the model learns the preference **with popularity divided out**. It retrieves items that are specific to the user but that hardly anyone, including that user, actually consumes.

### 4.2 The fix: logQ correction

Subtract $$\log Q(j)$$ from the score of every item **during training only**:

$$
s^c(u_b, i_j) = s(u_b, i_j) - \log Q(i_j)
$$

and use $$s^c$$ in the softmax. The two $$\log Q$$ terms cancel, and the raw score $$s$$, the one used at serving time, converges to $$\log P(i \mid u)$$, popularity included. This is the sampling-bias correction of Bengio and Senécal (2008) that Yi et al. (2019) applied to two-tower retrieval at YouTube.

$$Q(i)$$ is the probability that item $$i$$ appears in a batch: its share of the training interactions. On a fixed data set, count. On a stream, Yi et al. keep, per item (in a hash table), the step $$A$$ at which it was last seen and a moving average $$B$$ of the gap between two appearances, $$B \leftarrow (1 - \alpha) B + \alpha \, (t - A)$$; the sampling probability is estimated as $$1/B$$.

### 4.3 Worked example

One user, three items in the batch. Item 1 is the positive, a niche item. Item 2 is a blockbuster.

| | Item 1 (positive) | Item 2 | Item 3 |
|---|---|---|---|
| Score $$s / \tau$$ | 8.0 | 7.0 | 2.0 |
| Share of interactions $$Q$$ | 0.02 | 0.60 | 0.38 |
| $$-\log Q$$ | 3.91 | 0.51 | 0.97 |
| Corrected score | 11.91 | 7.51 | 2.97 |

- **Without correction**: softmax gives (0.730, 0.268, 0.002), loss 0.315. The gradient pushes the blockbuster down with weight 0.268.
- **With correction**: softmax gives (0.988, 0.012, 0.000), loss 0.012. The blockbuster is pushed down with weight 0.012, twenty times less.

The correction says: "item 2 is in this batch only because it is in every batch; its presence here is weak evidence that this user does not want it."

### 4.4 The other bias: accidental positives

The same item can be the positive of two rows of a batch. For the first row, the second copy is then counted as a negative, and the model is asked to push the positive away from itself. Mask those entries out of the softmax. In the same spirit, some systems mask in-batch items that the user is known to have interacted with.

## 5. Negative sampling

The choice of negatives defines what the model learns to distinguish.

| Negatives | What they teach | Problem |
|---|---|---|
| In-batch | Popular items the user did not pick | Popularity bias (section 4); items with no interaction are never negatives |
| Uniform from the catalogue | That most of the catalogue is irrelevant | Too easy: the loss saturates quickly |
| Mixed (in-batch plus uniform) | Both | One more ratio to tune |
| Hard negatives | Fine distinctions among plausible items | Risk of false negatives; unstable if overused |

Why uniform negatives matter: at serving time the model is asked to rank the **whole** catalogue, including the long tail of items that never appear in a batch. If it has only ever seen popular items as negatives, it has no idea where the tail belongs and may score it arbitrarily high. Mixed negative sampling (Yang et al., 2020, Google Play) adds a set of uniformly sampled items to each batch to cover that part of the space.

**Hard negatives** are items that are close to the positive but wrong:

- the top results of the current model that the user did not engage with (mined offline from the index, or online as the highest-scoring in-batch negatives),
- items of the same category or the same shop as the positive,
- items the ranker scored low.

A tempting source is **items that were shown and not clicked**. The Facebook search team reported that training with these as the negatives made retrieval clearly *worse* than random negatives (Huang et al., 2020). The reason is a distribution mismatch: shown items already passed the previous system's filter, so they are all fairly relevant, whereas retrieval faces a catalogue that is almost entirely irrelevant. Impressed negatives teach the ranking task, not the retrieval task. Their recipe: mostly easy negatives, with a small proportion of hard ones.

## 6. The algorithm step by step

**Training**

1. **Build the pairs.** From the logs, one row per positive event: user ID, the user's history and context as they were *just before* the event, item ID, item features.
2. **Estimate** $$Q(i)$$, the share of each item in the positive events.
3. **Split by time**: train on the past, validate on the following days.
4. **For each batch** of $$B$$ pairs:
   1. run the user tower on the $$B$$ users and the item tower on the $$B$$ items, normalise the outputs;
   2. optionally append extra negatives (uniform or hard) to the item side, giving $$B \times (B + N)$$ scores;
   3. compute the score matrix divided by $$\tau$$;
   4. subtract $$\log Q$$ of each column;
   5. mask accidental positives;
   6. apply the cross-entropy with the diagonal as the target, and take a gradient step on both towers.
5. **Monitor** Recall@K on the validation period, computed against the full catalogue.

**Indexing**

6. Run the item tower over the whole catalogue and write the vectors into an approximate nearest neighbour index. Repeat on a schedule, and immediately for new items.

**Serving**

7. At each request, build the user features, run the user tower (about a millisecond).
8. Query the index for the top few hundred items.
9. Remove items the user has already seen or that are not available, then hand the candidates to the ranker.

## 7. Code and experiment

### 7.1 Synthetic data with a known answer

To see the effects of sections 4 and 2 in isolation, generate data where the truth is known.

- 5000 users and 2000 items, each with a hidden 8-dimensional taste vector.
- What the model sees are 16 **noisy features** derived from those hidden vectors, plus the IDs.
- Item popularity follows a power law.
- A user picks item $$i$$ with probability proportional to **popularity times affinity**: $$\log P(i \mid u) = \log \text{pop}_i + 0.7 \, z_u^\top w_i + \text{const}$$.
- Each user has 20 training interactions and 1 held out for the test.
- 10 percent of the items are **cold**: all their training interactions are removed, but they still appear as test targets.

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

def make_data(seed=0, n_users=5000, n_items=2000, d=8, n_train=20, cold_frac=0.1):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n_users, d)); W = rng.normal(size=(n_items, d))
    Xu = Z @ rng.normal(size=(d, 16)) + 0.5 * rng.normal(size=(n_users, 16))   # observed user features
    Xi = W @ rng.normal(size=(d, 16)) + 0.5 * rng.normal(size=(n_items, 16))   # observed item features
    pop = 1.0 / np.arange(1, n_items + 1) ** 0.8; rng.shuffle(pop)
    logits = np.log(pop)[None, :] + 0.7 * Z @ W.T                              # true log p(i | u)
    P = np.exp(logits - logits.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    cold = rng.random(n_items) < cold_frac                                      # items unseen in training
    train, test = [], []
    for u in range(n_users):
        items = rng.choice(n_items, size=n_train + 1, replace=False, p=P[u])
        test.append((u, items[-1]))
        train += [(u, i) for i in items[:-1] if not cold[i]]
    return (torch.tensor(Xu, dtype=torch.float32), torch.tensor(Xi, dtype=torch.float32),
            np.array(train), np.array(test), cold)
```

### 7.2 The model

One class serves for both towers. It can use the features, the ID embedding, or both.

```python
class Tower(nn.Module):
    def __init__(self, n_ids, n_feat, dim=32, use_feat=True, use_id=True):
        super().__init__()
        self.use_feat, self.use_id = use_feat, use_id
        self.emb = nn.Embedding(n_ids, dim); nn.init.normal_(self.emb.weight, std=0.01)
        self.mlp = nn.Sequential(nn.Linear(n_feat, 64), nn.ReLU(), nn.Linear(64, dim))
    def forward(self, ids, feats):
        out = 0
        if self.use_feat: out = out + self.mlp(feats[ids])
        if self.use_id: out = out + self.emb(ids)
        return F.normalize(out, dim=-1)
```

### 7.3 The training loop

The whole method is the six lines in the inner loop.

```python
def train_two_tower(Xu, Xi, train, n_users, n_items, use_feat=True, use_id=True, logq=False,
                    tau=0.05, epochs=30, bs=1024, lr=3e-3, seed=0):
    torch.manual_seed(seed)
    ut = Tower(n_users, 16, use_feat=use_feat, use_id=use_id)
    it = Tower(n_items, 16, use_feat=use_feat, use_id=use_id)
    opt = torch.optim.Adam(list(ut.parameters()) + list(it.parameters()), lr=lr)
    counts = np.bincount(train[:, 1], minlength=n_items) + 1
    log_q = torch.tensor(np.log(counts / counts.sum()), dtype=torch.float32)
    data = torch.tensor(train)
    for ep in range(epochs):
        perm = torch.randperm(len(data))
        for k in range(0, len(data), bs):
            u, i = data[perm[k:k + bs]].T
            logits = ut(u, Xu) @ it(i, Xi).T / tau                 # B x B score matrix
            if logq: logits = logits - log_q[i][None, :]           # sampling-bias correction
            same = (i[:, None] == i[None, :]) & ~torch.eye(len(i), dtype=torch.bool)
            logits = logits.masked_fill(same, -1e9)                # accidental positives are not negatives
            loss = F.cross_entropy(logits, torch.arange(len(i)))
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return ut(torch.arange(n_users), Xu).numpy(), it(torch.arange(n_items), Xi).numpy()
```

### 7.4 Evaluation

Score every item for every user, remove the training items, and look at the rank of the held-out item.

```python
def recall(scores, train, test, cold, ks=(10, 100)):
    scores = scores.copy(); scores[train[:, 0], train[:, 1]] = -np.inf        # never recommend seen items
    target = scores[test[:, 0], test[:, 1]]
    rank = (scores > target[:, None]).sum(1)
    c = cold[test[:, 1]]
    return {f"R@{k}": ((rank < k).mean(), (rank[~c] < k).mean(), (rank[c] < k).mean()) for k in ks}
```

### 7.5 Results

Average of three seeds. About 91 500 training pairs; 9 percent of the test targets are cold items.

| Model | Recall@10 | Recall@100 | Recall@100, warm items | Recall@100, cold items |
|---|---|---|---|---|
| Popularity | 0.074 | 0.289 | 0.320 | 0.000 |
| Two-tower, IDs only | 0.029 | 0.255 | 0.280 | 0.024 |
| Two-tower, IDs only, logQ | 0.111 | 0.394 | 0.433 | 0.033 |
| Two-tower, features, logQ | **0.202** | **0.559** | **0.577** | **0.394** |

Three lessons, each one a section of this post.

**1. Without the correction, the two-tower model loses to popularity.** Recall@10 of 0.029 against 0.074. The model has learned affinity with popularity divided out, in a world where popularity is part of what drives every choice. This is not a toy artefact; it is the most common way a first two-tower model fails in production.

**2. One line fixes it.** Subtracting $$\log Q$$ multiplies Recall@10 by almost four (0.029 to 0.111) and puts the model above popularity.

**3. Features are what the towers are for.** The ID-only model is matrix factorisation: on cold items it is at chance level (0.033 at K = 100, where a random ranking would give 0.05). The feature towers reach 0.394 on items that were **never seen in training**, and they are also better on warm items, because with 20 interactions per user the features generalise where the IDs memorise.

One more result, left out of the table: adding the ID embeddings **on top of** the features made things worse here (Recall@10 of 0.076). With so few interactions per ID and no regularisation, the embeddings overfit. In production, with thousands of interactions per item, the ID embedding is the strongest feature of a warm item. The usual compromise is to use both, with dropout on the ID embedding so that the tower learns to do without it.

## 8. Serving: approximate nearest neighbour search

After training, the item vectors go into an index and the problem becomes: given a query vector, return the $$K$$ stored vectors with the largest dot product.

Exact search is a matrix product, linear in the catalogue size. It is perfectly fine up to roughly a million items, and it should be your baseline. Beyond that, approximate nearest neighbour (ANN) indexes trade a little recall for a large speed-up.

| Index | How it works | Knobs | Strong point | Weak point |
|---|---|---|---|---|
| **HNSW** | A multi-layer graph where each vector is linked to its near neighbours. The search walks greedily toward the query, from a sparse top layer to the dense bottom one | Links per node `M`, search width `efSearch` | Best recall for a given latency | Memory hungry, slow to build |
| **IVF** | Cluster the vectors with k-means. At query time, scan only the `nprobe` clusters nearest to the query | Number of clusters, `nprobe` | Simple, easy to shard | Recall drops near cluster borders |
| **Product quantisation (PQ)** | Split each vector into sub-vectors and replace each by the ID of its nearest centroid: a few bytes per vector | Bytes per vector | Billions of vectors in RAM | Lossy; re-rank the top results with exact vectors |
| **ScaNN** | IVF plus a quantisation that is trained to preserve inner products rather than distances | As above | Tuned for inner product search | Fewer integrations |

Libraries: FAISS (Meta), ScaNN (Google), `hnswlib`, Annoy and Voyager (Spotify), and most vector databases, which wrap one of the above.

### What goes wrong in serving

- **Version skew.** The user tower and the index must come from the **same training run**. Vectors from two different runs live in unrelated spaces, even if the code is identical. Deploy the two together, atomically.
- **Stale index.** New items need a vector the moment they are published: run the item tower on creation and insert, do not wait for the nightly rebuild.
- **Filters.** "In stock, in this country, not seen" can eliminate most of the top $$K$$. Either over-retrieve and filter, or use an index that supports filtering during the search.
- **ANN recall.** Measure the recall of the index against exact search on a sample of queries. If the index returns 90 percent of the true top 100, that 10 percent is lost for the whole funnel.

## 9. Evaluation, pitfalls, variants

### 9.1 Evaluation

- **Recall@K** against future interactions, with $$K$$ equal to the number of candidates you pass to the ranker (100 to 1000). Retrieval does not need to order its candidates well, it needs not to miss.
- Evaluate over the **full catalogue**. Metrics computed against a hundred sampled negatives are known to change the ranking of models (Krichene and Rendle, 2020).
- Report recall **by slice**: head and tail items, new and old items, new and old users. An average hides everything.
- Check the **overlap with existing retrieval sources**. A new source that returns the same candidates as item-kNN adds nothing; the value of a retriever is in the relevant items the others miss.
- The final judge is an **A/B test** of the whole funnel.

### 9.2 Pitfalls

| Symptom | Likely cause |
|---|---|
| Worse than popularity | No logQ correction, or temperature too high |
| Recommends only blockbusters | Over-corrected, or trained on clicks dominated by position bias |
| Random obscure items in the results | Tail items never seen as negatives: add uniform negatives |
| Great offline, flat online | Leakage: history features include the target event or later ones |
| Training loss stalls near $$\ln B$$ | Temperature too high, or outputs not normalised consistently |
| Good in training, garbage in serving | Feature skew between the offline pipeline and the online service, or mismatched tower and index versions |
| Collapses when hard negatives are added | Too many of them, or false negatives; lower the ratio |

### 9.3 Variants

- **Multi-interest towers.** One vector cannot represent a user who likes both cooking and motorbikes: the average points at neither. MIND (Alibaba, 2019) and PinnerSage (Pinterest, 2020) produce **several vectors per user**, one per interest, query the index with each, and merge.
- **Sequence encoders as the user tower.** Replace the mean-pooled history with a transformer. SASRec is exactly a two-tower model whose item tower is an embedding lookup.
- **Multi-task towers.** Several positives of different strengths (click, add to cart, purchase), with weights in the loss or separate heads.
- **Distillation from the ranker.** The ranker sees feature interactions the towers cannot. Train the towers to imitate the ranker's scores on the candidates, so that retrieval and ranking agree.
- **Late interaction.** Keep several vectors per item and per query and combine them with a cheap operation at the end (ColBERT in text search). More accurate than one dot product, heavier to index.
- **Generative retrieval** replaces the index altogether; see the last section of the [overview]({% post_url 2026-12-31-recommendation-systems-overview %}).

## 10. Who uses it

| Company | Surface | What they published |
|---|---|---|
| YouTube | Video candidate generation | Covington et al. (2016): the retrieval and ranking split, user vector from averaged watch history, softmax over videos. Yi et al. (2019): two towers with streaming logQ correction |
| Google Play | App retrieval | Yang et al. (2020): mixed negative sampling, in-batch plus uniform |
| Meta | Facebook search | Huang et al. (2020): embedding-based retrieval, hard negative mining, the finding on impressed negatives, FAISS serving |
| Meta | Instagram Explore | Engineering blog (2023): two-tower retrieval among the candidate sources |
| Amazon | Product search | Nigam et al. (2019), *Semantic Product Search*: query tower and product tower, trained on purchase logs, to retrieve products that keyword matching misses |
| Alibaba | Tmall home page | Li et al. (2019), MIND: multi-interest user tower |
| JD.com | Product search | Zhang et al. (2020), DPSR: personalised two-tower retrieval |
| Pinterest | Home feed, shopping | PinnerSage (2020) for multi-vector users, ItemSage (2022) for product embeddings |
| Uber Eats | Restaurant retrieval | Engineering blog (2023) |
| Etsy | Search | Unified embedding retrieval paper (2023) |

The pattern is the same everywhere: the two-tower model is **one candidate source among several**, next to item-to-item tables, graph walks and popularity, and a separate ranker decides the final order.

## 11. When to use it

**Use it when**

- the catalogue is too large to score with the ranker, roughly a million items and up;
- items or users are frequently new, and you have features that describe them;
- context should change the candidates: the query, the page, the time;
- you want one embedding space reused across surfaces (home, search, notifications, e-mail).

**Do not start with it when**

- the catalogue has a few thousand items: score everything with the ranker;
- you have only an interaction matrix and no features: implicit ALS or item-kNN give the same result with a tenth of the effort;
- you have no ranker behind it. A two-tower model alone gives mediocre final ordering.

### Strengths

- Sub-linear retrieval over hundreds of millions of items, in milliseconds.
- Handles item and user cold start through features.
- Item vectors are cached; only a small user network runs online.
- Takes any input modality, and the embeddings are reusable.
- Simple, well-understood training loop.

### Weaknesses

- **The dot product bottleneck.** No user feature can interact with an item feature before the final product. "This user likes cheap items *in this category only*" is hard to express. That expressiveness is the ranker's job.
- **One vector per user** blurs multiple interests unless you use a multi-interest variant.
- **Everything depends on the negatives.** Wrong sampling, wrong model, and the loss curve will not tell you.
- **Operational weight**: index builds, version alignment, online feature parity.
- Learns from logs of what the previous system showed, so it inherits its biases; it does not explore. Pair it with a [bandit]({% post_url 2026-12-31-bandits-part-2-contextual %}) or reserved exploration traffic.

## References

- Covington, Adams, Sargin. *Deep Neural Networks for YouTube Recommendations*. RecSys, 2016.
- Yi et al. *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*. RecSys, 2019.
- Yang et al. *Mixed Negative Sampling for Learning Two-tower Neural Networks in Recommendations*. WWW Companion, 2020.
- Huang et al. *Embedding-based Retrieval in Facebook Search*. KDD, 2020.
- Nigam et al. *Semantic Product Search*. KDD, 2019.
- Li et al. *Multi-Interest Network with Dynamic Routing for Recommendation at Tmall*. CIKM, 2019.
- Pal et al. *PinnerSage: Multi-Modal User Embedding Framework for Recommendations at Pinterest*. KDD, 2020.
- Bengio, Senécal. *Adaptive Importance Sampling to Accelerate Training of a Neural Probabilistic Language Model*. IEEE Transactions on Neural Networks, 2008.
- Krichene, Rendle. *On Sampled Metrics for Item Recommendation*. KDD, 2020.
- Malkov, Yashunin. *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs*. 2016.
- Johnson, Douze, Jégou. *Billion-scale Similarity Search with GPUs* (FAISS). 2017.
