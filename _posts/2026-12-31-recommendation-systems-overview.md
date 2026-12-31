---
title: "A Map of Recommendation Algorithms: How They Work, When to Use Them, and Who Runs Them"
date: 2026-12-31 20:20:00 +0100
categories: [Machine Learning, Recommender Systems]
tags: [recommender-systems, collaborative-filtering, matrix-factorization, deep-learning, algorithms, overview]
description: "A guided tour of recommendation algorithms, from popularity and item-based collaborative filtering to matrix factorisation, two-tower retrieval, sequential transformers and graph networks. For each one: the algorithm step by step, how to use it, when to use it, strengths, weaknesses, and the companies that run it."
math: true
mermaid: true
---

Recommender systems decide what you see on Netflix, Amazon, YouTube, Spotify, TikTok and most other products with a catalogue larger than a screen. The field has thirty years of algorithms behind it, and a new one is published every week, so it is hard to know which ones matter and which one fits a given problem.

This post is a map. For each algorithm that is actually used, it gives the same seven things:

1. **The idea** in a few lines.
2. **The algorithm step by step.**
3. **A worked example** with numbers, where one fits on a page.
4. **How to use it**: the data it needs, the library, the knobs that matter.
5. **When to use it.**
6. **Strengths and weaknesses.**
7. **Who uses it**, with a public source (a paper or an engineering blog).

It is the companion of the [map of RL algorithms]({% post_url 2026-12-31-reinforcement-learning-algorithms-overview %}) and of the [bandit series]({% post_url 2026-12-31-bandits-part-1-classic-algorithms %}), which cover the exploration side of recommendation in depth.

The numbers in the worked examples were computed with a short NumPy script before being pasted here.

## 1. The problem

You have **users**, **items** and a log of **interactions** between them. The task is to rank, for a given user at a given moment, the items they have not seen by how much they are likely to want them.

Two kinds of feedback exist, and the difference shapes everything that follows.

| | Explicit feedback | Implicit feedback |
|---|---|---|
| Examples | Star ratings, thumbs up or down | Clicks, views, purchases, listening time |
| Volume | Small: few users rate | Huge: every action is logged |
| Meaning of a missing entry | Unknown | Unknown **or** not interested |
| Negative signal | Yes, a low rating | No, only absence |
| Typical objective | Predict the rating | Rank the items the user will interact with |

Almost every production system today runs on implicit feedback. Ratings made the field famous through the Netflix Prize, but Netflix itself moved from stars to thumbs and to viewing behaviour.

### The running example

Five users rate four films from 1 to 5. A question mark means "not rated".

| | M1 | M2 | M3 | M4 |
|---|---|---|---|---|
| **Ana** | 5 | 4 | ? | 1 |
| **Ben** | 4 | 5 | 1 | 2 |
| **Cleo** | 1 | 2 | 5 | 4 |
| **Dan** | 2 | 1 | 4 | 5 |
| **Eve** | 5 | ? | 2 | ? |

The question used throughout the post: **should we recommend M3 to Ana?** By eye, no. Ana agrees with Ben, who hated M3, and disagrees with Cleo and Dan, who loved it. A good algorithm should predict a low rating, somewhere below 2.

## 2. The map

```mermaid
flowchart TD
    RS[Recommendation algorithms]
    RS --> NP[Non-personalised: popularity, trending]
    RS --> CB[Content-based: TF-IDF, embeddings]
    RS --> CF[Collaborative filtering]
    RS --> FE[Feature-based rankers]
    RS --> DL[Deep retrieval and sequence models]
    RS --> EX[Exploration]
    CF --> KNN[Neighbourhood: user-kNN, item-kNN]
    CF --> MF[Matrix factorisation: SVD, ALS, BPR, EASE]
    FE --> FM[Factorisation machines, FFM]
    FE --> GB[GBDT and learning to rank]
    FE --> CTR[Deep CTR: Wide and Deep, DeepFM, DLRM, DIN]
    DL --> I2V[item2vec]
    DL --> TT[Two-tower retrieval with ANN search]
    DL --> SEQ[Sequential: GRU4Rec, SASRec, BERT4Rec]
    DL --> GR[Graph: random walks, PinSage, LightGCN]
    DL --> GEN[Generative retrieval, LLMs]
    EX --> BA[Bandits and RL]
```

Two ideas organise the whole field.

**Content versus collaboration.** A content-based method recommends items that *look like* what you liked, using item attributes. A collaborative method recommends items that *people like you* liked, using only the interaction log. Collaborative methods are stronger when there is data and useless when there is none (the **cold start** problem). Most modern models are hybrids that take both kinds of input.

**The funnel.** No single model scores a catalogue of millions of items for every request. Production systems are cascades:

```mermaid
flowchart LR
    C["Catalogue: millions of items"] --> R["Retrieval: several cheap sources, about 1000 candidates"]
    R --> K["Ranking: one heavy model scores each candidate"]
    K --> RR["Re-ranking: diversity, business rules, exploration"]
    RR --> U["Page: about 10 items"]
```

| Stage | Items in | Budget per item | Typical algorithms |
|---|---|---|---|
| Retrieval (candidate generation) | Millions | Microseconds | Popularity, item-kNN, matrix factorisation, two-tower, graph walks |
| Ranking | Hundreds to thousands | About a millisecond | GBDT, factorisation machines, deep CTR models |
| Re-ranking | Tens | Free | Diversity (MMR, DPP), freshness, bandits, business rules |

So "which algorithm should I use" is usually the wrong question. The right one is "which algorithm at which stage". The sections below say where each one fits.

## 3. Popularity and trending

### The idea

Recommend what everybody likes. No personalisation at all. It is the baseline every other method must beat, and it beats more of them than papers admit.

### Step by step

1. Choose a time window (last day, last week) and an event (purchase, play, click).
2. Count events per item in the window, optionally with **time decay**: an event of age $$\Delta t$$ counts $$e^{-\Delta t / \tau}$$.
3. If the score is an average (a rating, a click-through rate), **shrink it toward the global mean** so that items with two votes do not top the list:

   $$
   \text{score}_i = \frac{n_i \, \bar{r}_i + m \, C}{n_i + m}
   $$

where $$n_i$$ is the number of votes, $$\bar{r}_i$$ the item's average, $$C$$ the global average and $$m$$ a prior strength, the number of votes at which you start trusting the item.

4. Sort, filter out what the user already consumed, serve the top $$K$$. Optionally compute one list per segment (country, category, device).

### Worked example

Global mean $$C = 3.5$$, prior $$m = 50$$.

| Item | Votes | Average | Shrunk score |
|---|---|---|---|
| A | 2 | 5.0 | $$(2 \cdot 5.0 + 50 \cdot 3.5) / 52 = 3.56$$ |
| B | 400 | 4.5 | $$(400 \cdot 4.5 + 50 \cdot 3.5) / 450 = 4.39$$ |

Sorting by raw average puts A first on the strength of two votes. The shrunk score puts B first, which is what you want.

### How to use it

A SQL query and a cron job. The only decisions are the window, the decay $$\tau$$ and the prior $$m$$. Recompute hourly for news, daily for a shop.

### When to use it

- Day one of any recommender project, as the baseline and the fallback.
- New and anonymous users, for whom there is nothing to personalise on.
- As one of the candidate sources in retrieval, always.

### Strengths

- Trivial to build, explain and debug.
- No cold start for users.
- Very hard to beat on metrics dominated by head items.

### Weaknesses

- Not personalised.
- Rich get richer: popular items get more exposure, hence more clicks, hence more popularity.
- New items never surface without a boost.

### Who uses it

- **IMDb** published the shrunk-average formula above for its Top 250 list.
- **Reddit** and **Hacker News** rank front pages by votes with time decay.
- Every large platform keeps a "Trending" or "Top 10" row (Netflix Top 10, YouTube Trending, Spotify charts) and uses popularity as a fallback candidate source.

## 4. Content-based filtering

### The idea

Describe each item by a vector of attributes. Describe each user by the vectors of the items they liked. Recommend the items closest to the user.

### Step by step

1. **Build an item vector** $$x_i$$: genres and tags (one-hot), text (TF-IDF or a sentence embedding), image or audio (an embedding from a pretrained network).
2. **Build a user profile** $$u$$ as a weighted sum of the vectors of items the user interacted with, the weight being the rating minus the user's mean, or simply 1 for a click:

   $$
   u = \sum_{i \in \mathcal{I}_u} (r_{ui} - \bar{r}_u) \, x_i
   $$

3. **Score** every candidate item by cosine similarity:

   $$
   \text{score}(u, i) = \frac{u^\top x_i}{\lVert u \rVert \, \lVert x_i \rVert}
   $$

4. Remove items already seen and return the top $$K$$.

A stronger variant replaces steps 2 and 3 with a classifier per user, or one global model fed with user and item features. That is where content-based filtering merges into the feature-based rankers of sections 8 to 10.

### Worked example

Describe the four films by three genres, (action, comedy, romance):

| Film | Vector |
|---|---|
| M1 | (1, 0, 0) |
| M2 | (1, 1, 0) |
| M3 | (0, 0, 1) |
| M4 | (0, 1, 1) |

Ana rated M1, M2, M4 as 5, 4, 1. Her mean is 3.33, so the weights are +1.67, +0.67, −2.33. Her profile is

$$
u = 1.67 \cdot (1,0,0) + 0.67 \cdot (1,1,0) - 2.33 \cdot (0,1,1) = (2.33, \; -1.67, \; -2.33)
$$

She likes action, dislikes comedy a little and romance a lot. The cosine with M3 = (0, 0, 1) is

$$
\frac{-2.33}{\sqrt{2.33^2 + 1.67^2 + 2.33^2} \cdot 1} = \frac{-2.33}{3.70} = -0.63
$$

Strongly negative: do not recommend M3. Notice that no other user was needed to reach this conclusion.

### How to use it

- Data: an item catalogue with usable metadata. No interaction history from other users.
- Tools: `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`) for text; `sentence-transformers` or any pretrained encoder for embeddings; a vector index (FAISS, `hnswlib`, pgvector) once the catalogue is large.
- Knobs: which fields go into the vector and their weights. This is feature engineering, and it is where the quality is.

### When to use it

- **Item cold start**: new articles, new products, new tracks that nobody has touched yet.
- Catalogues with rich content and fast turnover: news, job ads, classifieds, real estate.
- Small user bases where collaborative signals are too sparse.
- When you must explain the recommendation ("because you read about X").

### Strengths

- Works for an item from the second it is published.
- Needs no data about other users, so it works with few users and raises fewer privacy questions.
- Transparent.

### Weaknesses

- **Over-specialisation**: it recommends more of the same and never surprises.
- Only as good as the metadata. Two items with identical tags and very different quality look the same.
- Does not learn taste patterns that cross attributes ("people who buy nappies buy beer").
- Still has user cold start.

### Who uses it

- **Pandora** built its radio on the Music Genome Project, in which musicologists label each song with several hundred attributes.
- **Spotify** trains audio models on raw sound to place brand-new tracks, which have no listening history, near similar music (the work started with Sander Dieleman's 2014 convolutional network on spectrograms).
- **Google News** added a content-based profile of each user's interests to its collaborative system (Liu et al., 2010).
- News and job platforms in general, because their items are born and die in days.

## 5. Neighbourhood collaborative filtering

Collaborative filtering (CF) ignores what items *are* and looks only at who interacted with what. The two oldest versions are still in use.

### 5.1 User-based kNN

#### The idea

Find the users whose tastes are closest to yours and recommend what they liked.

#### Step by step

1. Compute each user's mean rating $$\bar{r}_u$$.
2. For each pair of users, compute a **similarity** on the items both rated. The usual choice is the Pearson correlation, the cosine of the mean-centred ratings:

   $$
   \text{sim}(u, v) = \frac{\sum_{i \in \mathcal{I}_{uv}} (r_{ui} - \bar{r}_u)(r_{vi} - \bar{r}_v)}{\sqrt{\sum_{i \in \mathcal{I}_{uv}} (r_{ui} - \bar{r}_u)^2} \, \sqrt{\sum_{i \in \mathcal{I}_{uv}} (r_{vi} - \bar{r}_v)^2}}
   $$

3. For the target user $$u$$ and item $$i$$, take the $$k$$ most similar users who rated $$i$$: the neighbourhood $$N_k(u, i)$$.
4. Predict the user's mean plus the similarity-weighted average of the neighbours' **deviations from their own means**:

   $$
   \hat{r}_{ui} = \bar{r}_u + \frac{\sum_{v \in N_k(u,i)} \text{sim}(u, v) \, (r_{vi} - \bar{r}_v)}{\sum_{v \in N_k(u,i)} \lvert \text{sim}(u, v) \rvert}
   $$

5. Do this for all unseen items and return the top $$K$$.

#### Worked example

Means: Ana 3.33, Ben 3.0, Cleo 3.0, Dan 3.0, Eve 3.5.

Similarity between Ana and Ben on M1, M2, M4. Ana's centred ratings are (1.67, 0.67, −2.33), Ben's are (1, 2, −1).

$$
\text{sim}(\text{Ana}, \text{Ben}) = \frac{1.67 + 1.33 + 2.33}{2.94 \times 2.45} = \frac{5.33}{7.21} = 0.74
$$

Doing the same for the others:

| Neighbour | Co-rated items | Similarity to Ana | Deviation on M3 |
|---|---|---|---|
| Ben | 3 | +0.74 | 1 − 3.0 = −2.0 |
| Cleo | 3 | −0.88 | 5 − 3.0 = +2.0 |
| Dan | 3 | −0.87 | 4 − 3.0 = +1.0 |
| Eve | 1 | +1.00 | 2 − 3.5 = −1.5 |

Eve's similarity of exactly 1 is an artefact: with a single co-rated item the correlation is always +1 or −1. Real systems require a minimum overlap or shrink the similarity by $$n / (n + \beta)$$, where $$n$$ is the number of co-rated items. Dropping Eve:

$$
\hat{r}_{\text{Ana}, M3} = 3.33 + \frac{0.74 \cdot (-2) + (-0.88) \cdot 2 + (-0.87) \cdot 1}{0.74 + 0.88 + 0.87} = 3.33 + \frac{-4.10}{2.49} = 1.68
$$

Predicted rating 1.68. Do not recommend. Note how the negative similarities are informative: Cleo loving M3 is evidence that Ana will not.

#### How to use it

- Libraries: `surprise` (`KNNWithMeans`, `KNNBaseline`) for ratings, `implicit` (`CosineRecommender`, `BM25Recommender`) for implicit data by passing the transposed matrix.
- Knobs: $$k$$ (20 to 50 is typical), the similarity measure, the shrinkage $$\beta$$, the minimum overlap.

#### When to use it

- Small to medium communities where the number of users is not much larger than the number of items.
- When "users like you also liked" is the explanation you want to show.

#### Strengths

- No training, simple, explainable.
- Picks up new ratings immediately.

#### Weaknesses

- Does not scale: similarity between all pairs of users is quadratic, and users change constantly, so the neighbourhoods go stale.
- Sparse data means few co-rated items and noisy similarities.
- Cold start for both new users and new items.

#### Who uses it

- **GroupLens** (1994, Usenet news) and **Ringo** (1995, music) were the original systems; the MovieLens data sets come from that research group.
- It is mostly historical in large products. Amazon's 2003 paper explains that they abandoned it for item-based CF because it could not scale to their user base.

### 5.2 Item-based kNN

#### The idea

Flip the matrix. Compute similarities between **items** instead of users: two items are similar if the same people liked both. Then recommend items similar to those the user already liked. Items are fewer and far more stable than users, so the similarities can be computed offline once and looked up at serving time.

#### Step by step

1. For each pair of items, compute a similarity over the users who interacted with both. With ratings, use the **adjusted cosine**, which subtracts each user's mean first:

   $$
   \text{sim}(i, j) = \frac{\sum_{u \in \mathcal{U}_{ij}} (r_{ui} - \bar{r}_u)(r_{uj} - \bar{r}_u)}{\sqrt{\sum_{u \in \mathcal{U}_{ij}} (r_{ui} - \bar{r}_u)^2} \, \sqrt{\sum_{u \in \mathcal{U}_{ij}} (r_{uj} - \bar{r}_u)^2}}
   $$

   With implicit data, use the co-occurrence count normalised by popularity: $$\text{sim}(i,j) = \dfrac{n_{ij}}{\sqrt{n_i \, n_j}}$$, where $$n_{ij}$$ is the number of users who touched both.

2. Keep, for each item, only its top $$k$$ neighbours. This is the **item-to-item table**, stored in a key-value store.
3. At request time, look up the neighbours of the user's recent items and score each candidate $$j$$:

   $$
   \hat{r}_{uj} = \bar{r}_u + \frac{\sum_{i \in \mathcal{I}_u} \text{sim}(i, j) \, (r_{ui} - \bar{r}_u)}{\sum_{i \in \mathcal{I}_u} \lvert \text{sim}(i, j) \rvert}
   $$

   With implicit data the score is simply the sum of similarities to the user's items.

4. Remove what the user already has, return the top $$K$$.

#### Worked example

Similarity of M3 to M4, over the users who rated both: Ben, Cleo, Dan. Their centred ratings are (−1, +1, +2) for M4 and (−2, +2, +1) for M3.

$$
\text{sim}(M3, M4) = \frac{2 + 2 + 2}{\sqrt{6} \cdot \sqrt{9}} = \frac{6}{7.35} = 0.82
$$

All three:

| Item | Adjusted cosine with M3 | Ana's deviation |
|---|---|---|
| M1 | −0.96 | 5 − 3.33 = +1.67 |
| M2 | −0.89 | 4 − 3.33 = +0.67 |
| M4 | +0.82 | 1 − 3.33 = −2.33 |

$$
\hat{r}_{\text{Ana}, M3} = 3.33 + \frac{(-0.96)(1.67) + (-0.89)(0.67) + (0.82)(-2.33)}{0.96 + 0.89 + 0.82} = 3.33 + \frac{-4.10}{2.67} = 1.80
$$

Predicted rating 1.80, in line with user-kNN.

**Why the centring matters.** With the plain cosine on raw ratings, the three similarities come out as +0.59, +0.54 and +0.97, all positive because ratings are all positive, and the prediction is 2.89: "no strong opinion". The plain cosine cannot see that M1 and M3 are opposites. On implicit data, where there is no scale to centre, the popularity normalisation plays the same role.

#### How to use it

- Libraries: `implicit` (`CosineRecommender`, `TFIDFRecommender`, `BM25Recommender`), `surprise` with `user_based=False`, or a few lines of sparse matrix algebra: `S = X.T @ X` followed by normalisation.
- Knobs: $$k$$, the normalisation (cosine, TF-IDF, BM25 weighting of the matrix makes a real difference on implicit data), the time window, and a cap on very active users, who otherwise connect everything to everything.
- Serving: a lookup per recent item, then a merge. A few milliseconds.

#### When to use it

- E-commerce and media with a catalogue that changes slowly compared with user activity.
- "Customers who bought this also bought" and "more like this" widgets, where the context is one item.
- As the first personalised candidate source after popularity. It is the best quality per engineering hour in the field.

#### Strengths

- Similarities are precomputed, serving is a lookup, and it scales to hundreds of millions of users.
- Reacts instantly to a new user action without retraining.
- Explainable: "because you watched X".
- A properly tuned item-kNN is a strong baseline that many published neural models fail to beat (Ferrari Dacrema et al., 2019).

#### Weaknesses

- Item cold start: a new item has no co-occurrences.
- Popularity bias if the normalisation is poor.
- Only pairwise relations. It cannot represent "users who like A and B but not C".
- The table is quadratic in the worst case; truncation to top $$k$$ is mandatory.

#### Who uses it

- **Amazon** invented and patented item-to-item CF (Linden, Smith and York, 2003) and described in 2017 how it still powers a large share of the site's recommendations.
- **YouTube**'s first published system (Davidson et al., 2010) built related videos from co-visitation counts.
- **Netflix** uses item similarity for its "Because you watched" rows.
- Nearly every e-commerce site has an item-to-item widget on its product pages.

## 6. Matrix factorisation

### The idea

Represent each user by a vector $$p_u \in \mathbb{R}^k$$ and each item by a vector $$q_i \in \mathbb{R}^k$$, with $$k$$ small (16 to 256), such that the dot product predicts the interaction:

$$
\hat{r}_{ui} = \mu + b_u + b_i + p_u^\top q_i
$$

Here $$\mu$$ is the global mean and $$b_u$$, $$b_i$$ are user and item biases. The coordinates are **latent factors** that the model discovers by itself: one might end up meaning "serious versus funny", another "for children". This is the idea that won the Netflix Prize, and every neural recommender since is a descendant of it.

There are three training recipes, for three kinds of data.

### 6.1 SGD on ratings (Funk SVD)

#### Step by step

Minimise the regularised squared error over the **observed** ratings only:

$$
\min_{p, q, b} \sum_{(u,i) \in \text{observed}} (r_{ui} - \hat{r}_{ui})^2 + \lambda \left( \lVert p_u \rVert^2 + \lVert q_i \rVert^2 + b_u^2 + b_i^2 \right)
$$

1. Initialise all vectors with small random numbers and biases at 0.
2. Shuffle the observed ratings. For each $$(u, i, r_{ui})$$:
   - compute the error $$e_{ui} = r_{ui} - \hat{r}_{ui}$$,
   - update, with learning rate $$\eta$$:

   $$
   \begin{aligned}
   b_u &\leftarrow b_u + \eta \, (e_{ui} - \lambda b_u) \\
   b_i &\leftarrow b_i + \eta \, (e_{ui} - \lambda b_i) \\
   p_u &\leftarrow p_u + \eta \, (e_{ui} \, q_i - \lambda p_u) \\
   q_i &\leftarrow q_i + \eta \, (e_{ui} \, p_u - \lambda q_i)
   \end{aligned}
   $$

3. Repeat for 20 to 100 epochs, stopping when the validation error stops improving.
4. To recommend, compute $$\hat{r}_{ui}$$ for the unseen items and take the top $$K$$.

#### Worked example

One update, biases left out. $$\mu = 3.0$$, $$k = 2$$, $$p_u = (0.5, 0.1)$$, $$q_i = (0.4, 0.2)$$, true rating $$r = 5$$, $$\eta = 0.1$$, $$\lambda = 0.1$$.

- Prediction: $$3.0 + 0.5 \cdot 0.4 + 0.1 \cdot 0.2 = 3.22$$.
- Error: $$e = 5 - 3.22 = 1.78$$.
- $$p_u \leftarrow (0.5, 0.1) + 0.1 \, [1.78 \cdot (0.4, 0.2) - 0.1 \cdot (0.5, 0.1)] = (0.566, 0.135)$$.
- $$q_i \leftarrow (0.4, 0.2) + 0.1 \, [1.78 \cdot (0.5, 0.1) - 0.1 \cdot (0.4, 0.2)] = (0.485, 0.216)$$.
- New prediction: $$3.0 + 0.566 \cdot 0.485 + 0.135 \cdot 0.216 = 3.30$$.

The prediction moved from 3.22 to 3.30, toward the true 5. Both vectors moved toward each other. Millions of such nudges arrange users and items in a space where proximity means affinity.

### 6.2 ALS on implicit feedback

With clicks or plays there are no ratings, and training on observed entries only would teach the model that everything is liked. Hu, Koren and Volinsky (2008) proposed to use **all** cells of the matrix, with a weight.

#### Step by step

1. Turn the raw count $$r_{ui}$$ (plays, purchases) into a **preference** $$x_{ui} = 1$$ if $$r_{ui} > 0$$, else 0, and a **confidence** $$c_{ui} = 1 + \alpha \, r_{ui}$$. An unobserved cell is a weak negative, a cell with 50 plays is a strong positive.
2. Minimise over every user and item pair:

   $$
   \min_{p, q} \sum_{u, i} c_{ui} \, (x_{ui} - p_u^\top q_i)^2 + \lambda \left( \sum_u \lVert p_u \rVert^2 + \sum_i \lVert q_i \rVert^2 \right)
   $$

3. **Alternate.** With the item vectors fixed, the problem is a separate ridge regression for each user, with a closed-form solution:

   $$
   p_u = (Q^\top C_u Q + \lambda I)^{-1} Q^\top C_u \, x_u
   $$

   where $$Q$$ stacks the item vectors and $$C_u$$ is the diagonal matrix of that user's confidences. Then fix the users and solve the symmetric problem for each item.
4. Repeat 10 to 20 times. Each half-step is embarrassingly parallel, which is why ALS is the algorithm of choice on Spark.

#### How the dense sum is affordable

The sum runs over all cells, but $$Q^\top C_u Q = Q^\top Q + Q^\top (C_u - I) Q$$. The first term is computed once for all users, and the second involves only the items the user touched. The cost is linear in the number of interactions.

### 6.3 BPR: optimise the ranking directly

Rendle et al. (2009) observed that we do not care about predicting 1 or 0, only about the **order**. Bayesian Personalised Ranking trains on triples $$(u, i, j)$$ where the user interacted with $$i$$ and not with $$j$$, and asks for $$i$$ to score higher.

#### Step by step

1. Sample a user $$u$$, a positive item $$i$$ from their history and a negative item $$j$$ at random from the rest.
2. Compute the score difference $$\hat{x}_{uij} = p_u^\top q_i - p_u^\top q_j$$.
3. Take a gradient step on $$\ln \sigma(\hat{x}_{uij})$$, where $$\sigma$$ is the sigmoid. With $$g = 1 - \sigma(\hat{x}_{uij})$$:

   $$
   \begin{aligned}
   p_u &\leftarrow p_u + \eta \, (g \, (q_i - q_j) - \lambda p_u) \\
   q_i &\leftarrow q_i + \eta \, (g \, p_u - \lambda q_i) \\
   q_j &\leftarrow q_j + \eta \, (-g \, p_u - \lambda q_j)
   \end{aligned}
   $$

4. Repeat for millions of triples.

#### Worked example

$$p_u = (0.5, 0.1)$$, positive $$q_i = (0.4, 0.2)$$, negative $$q_j = (0.3, 0.6)$$, $$\eta = 0.1$$, $$\lambda = 0.01$$.

- $$\hat{x}_{uij} = 0.22 - 0.21 = 0.01$$: the model barely prefers the positive.
- $$\sigma(0.01) = 0.5025$$, so $$g = 0.4975$$.
- After the update: $$p_u = (0.504, 0.080)$$, $$q_i = (0.424, 0.205)$$, $$q_j = (0.275, 0.594)$$.
- New difference: 0.044.

The gap between the positive and the negative item more than quadrupled in one step. When the model already ranks the pair correctly by a wide margin, $$g$$ goes to 0 and the triple teaches nothing, which is why sampling **hard** negatives matters so much in practice.

### How to use matrix factorisation

| Data | Recipe | Library |
|---|---|---|
| Explicit ratings | SGD, SVD++ | `surprise` (`SVD`, `SVDpp`) |
| Implicit, large | ALS | `implicit` (`AlternatingLeastSquares`), Spark MLlib `ALS(implicitPrefs=True)` |
| Implicit, ranking metric | BPR, WARP | `implicit` (`BayesianPersonalizedRanking`), `lightfm` |
| Implicit plus item and user features | Hybrid MF | `lightfm` |

- Knobs: the number of factors $$k$$ (start at 64), the regularisation $$\lambda$$, and for ALS the confidence scale $$\alpha$$ (the paper used 40; tune it). These three matter far more than the choice between ALS and BPR.
- Serving: store the vectors; for a user, compute dot products against all items, or query an approximate nearest neighbour index (section 12). Item-to-item similarity comes for free as the cosine between item vectors.
- New users: with ALS, a new user's vector can be computed on the fly from their first interactions with one ridge regression, without retraining.

### When to use it

- You have a user-item interaction log and little else, from tens of thousands to billions of interactions.
- As a retrieval stage, and as a source of embeddings to feed a ranker.
- As the serious baseline before any neural model.

### Strengths

- Compact, fast to train, fast to serve.
- Generalises across the whole matrix: it can link two users who share no item, through intermediate users. kNN cannot.
- The embeddings are reusable for clustering, similarity and as features.
- ALS parallelises trivially and has few hyperparameters.

### Weaknesses

- Cold start for users and items that were not in training.
- A pure dot product of two identifiers: no context (time, device), no side features, no order of events. Adding them is what the next sections are about.
- Factors are not interpretable.
- Batch retraining; the model is always a little stale.

### Who uses it

- **Netflix**: the Netflix Prize (2006 to 2009) was won by ensembles built around matrix factorisation. Netflix reported putting two of the methods, SVD++ and restricted Boltzmann machines, into production.
- **Spotify**: implicit matrix factorisation on listening data was the core of Discover Weekly, as described in talks by its engineers.
- **Facebook** described running ALS-based collaborative filtering over more than a billion users on Apache Giraph (engineering blog, 2015).
- **Netflix research** also produced **EASE** (Steck, 2019), a linear item-to-item model with a closed-form solution that sits between item-kNN and MF and is one of the strongest simple baselines on implicit data. Its predecessor SLIM (Ning and Karypis, 2011) is the same idea with sparsity.

## 7. Factorisation machines

### The idea

Matrix factorisation takes two inputs, a user ID and an item ID. A factorisation machine (FM, Rendle 2010) takes **any feature vector** $$x$$ (user ID, item ID, category, device, hour, last item viewed, all one-hot encoded) and models every pairwise interaction between features through the dot product of learned vectors:

$$
\hat{y}(x) = w_0 + \sum_{i=1}^{n} w_i x_i + \sum_{i=1}^{n} \sum_{j=i+1}^{n} \langle v_i, v_j \rangle \, x_i x_j
$$

With only a user and an item feature active, this is exactly matrix factorisation with biases. With more features it generalises it. Because the interaction weight of a pair is a dot product and not a free parameter, the model can estimate interactions for pairs it has **never seen together**, which is what makes it work on very sparse data.

### Step by step

1. Encode each training example as a sparse vector: one-hot for each categorical field, raw or bucketed value for numeric fields.
2. Give every feature $$i$$ a weight $$w_i$$ and a vector $$v_i \in \mathbb{R}^k$$.
3. Compute the prediction. The double sum looks quadratic, but it rewrites in linear time:

   $$
   \sum_{i<j} \langle v_i, v_j \rangle x_i x_j = \frac{1}{2} \sum_{f=1}^{k} \left[ \left( \sum_i v_{i,f} \, x_i \right)^2 - \sum_i v_{i,f}^2 \, x_i^2 \right]
   $$

4. Apply a sigmoid for click prediction and minimise the log loss with SGD or Adagrad, with L2 regularisation.
5. **Field-aware FM** (FFM, Juan et al. 2016) gives each feature one vector *per field* of the other feature: the user vector used against an item is different from the one used against a device. More parameters, better accuracy on ad data.

### Worked example

Three active features: user = Ana, item = M3, genre = romance. $$w_0 = 0.1$$, weights $$0.2, 0.3, -0.1$$, vectors $$v_\text{Ana} = (0.5, 0.1)$$, $$v_\text{M3} = (0.4, 0.2)$$, $$v_\text{rom} = (0.2, -0.3)$$.

- Linear part: $$0.1 + 0.2 + 0.3 - 0.1 = 0.5$$.
- Pairs: Ana with M3 $$= 0.22$$, Ana with romance $$= 0.07$$, M3 with romance $$= 0.02$$. Sum $$0.31$$.
- Score $$0.81$$, click probability $$\sigma(0.81) = 0.69$$.

The term "Ana with romance" is what matrix factorisation lacks: it transfers what the model knows about Ana's taste for a genre to a film she has never seen and that may have no ratings at all.

### How to use it

- Libraries: `libFM` (the original), `xLearn` and `libffm` for FFM, `fastFM`, and `lightfm` for the hybrid MF special case.
- Data format: one line per impression with its label and the list of active features.
- Knobs: $$k$$ (4 to 16 for FFM, 8 to 64 for FM), learning rate, regularisation, and the feature set. Hash high-cardinality features into a fixed number of buckets.

### When to use it

- Click-through and conversion prediction on sparse categorical data: advertising, feeds.
- When context matters (time, device, position, query) and matrix factorisation cannot take it.
- When you need cold-start behaviour through side features without a deep learning stack.

### Strengths

- Handles any features, including context, with linear cost.
- Learns interactions between features that never co-occurred in training.
- Subsumes matrix factorisation, SVD++ and several other models as special cases.
- Light enough to serve at very high request rates.

### Weaknesses

- Only second-order interactions in practice.
- FFM models are large (parameters grow with features times fields times $$k$$).
- Needs careful feature engineering; superseded by deep models where data and hardware allow.

### Who uses it

- **Criteo**: FFM won the Criteo and Avazu click prediction challenges on Kaggle (2014 and 2015), and Criteo described its use in their production advertising system (Juan, Lefortier and Chapelle, 2017).
- **Huawei** built DeepFM on top of it for its app store (section 9).
- Ad tech in general used FM and FFM as the standard click model between logistic regression and deep networks.

## 8. Gradient-boosted trees and learning to rank

### The idea

Forget IDs and embeddings for a moment. For each (user, candidate item) pair, compute a few hundred **hand-made features**: the user's click rate on this category in the last 7 days, the item's popularity, the price relative to the user's average basket, the matrix factorisation score, the hours since publication. Then train gradient-boosted decision trees (GBDT) to predict the click or, better, to order the list. This is the classic **ranking stage**.

### Step by step

1. **Log impressions**: for each list shown, which items were displayed, at which positions, and which were clicked or bought.
2. **Build features** for every (request, item) row: user features, item features, user-item cross features, context. Features must be computed **as they were at the time of the impression**, or the model learns from the future.
3. **Choose the objective**:
   - *Pointwise*: predict the click probability with log loss. Simple, calibrated.
   - *Pairwise*: for each pair of items in the same list with different labels, push the better one higher.
   - *Listwise*: **LambdaMART** weights each pair's gradient by how much swapping the two items would change the list metric:

   $$
   \lambda_{ij} = \frac{-1}{1 + e^{s_i - s_j}} \cdot \lvert \Delta \text{NDCG}_{ij} \rvert
   $$

   A mistake at the top of the list costs more than one at the bottom.

4. **Boost**: each new tree fits the gradients left by the previous ones. A few hundred to a few thousand trees.
5. **Serve**: retrieve candidates, compute their features, score, sort.

### How to use it

- Libraries: LightGBM (`LGBMRanker`, `objective="lambdarank"`), XGBoost (`rank:ndcg`), CatBoost (`YetiRank`).
- Data: rows grouped by request, a relevance label, and the group sizes.
- Knobs: number of leaves, learning rate, number of trees, minimum samples per leaf. Defaults are good.
- The real work is the **feature store**: the same feature must have the same value in training and in serving. Most ranking bugs are training-serving skew.

### When to use it

- The ranking stage, with tabular features and up to hundreds of millions of rows.
- Teams without deep learning infrastructure. A GBDT ranker on top of item-kNN and matrix factorisation candidates is a complete, competitive system.
- When you need to understand the model: feature importance and SHAP values work well on trees.

### Strengths

- State of the art on tabular features, with little tuning.
- Handles mixed scales, missing values and non-linearities with no preprocessing.
- Fast to train on CPUs, fast to serve, interpretable.
- Optimises ranking metrics directly.

### Weaknesses

- Cannot learn embeddings: high-cardinality IDs, text, images and sequences must be turned into features by another model first.
- No incremental training; you retrain from scratch.
- Quality is capped by the features you thought of.

### Who uses it

- **Microsoft**: LambdaMART comes from Microsoft Research (Burges) and powered Bing's ranking; an ensemble of it won the Yahoo Learning to Rank Challenge in 2010.
- **Facebook**: the 2014 ads paper (He et al.) used boosted trees to transform features, feeding a logistic regression.
- **Airbnb**: search ranking ran on GBDT for years before the move to neural networks described by Haldar et al. (2019), who are candid about how hard the trees were to beat.
- GBDT rankers remain the default in most mid-sized e-commerce and marketplace companies.

## 9. Deep CTR models: Wide and Deep, DeepFM, DLRM, DIN

### The idea

Replace the hand-made cross features with **learned embeddings** for every categorical feature, and let a neural network find the interactions. All the models in this family share the same skeleton and differ only in how they combine the embeddings.

| Model | Year, origin | How features interact |
|---|---|---|
| Wide and Deep | 2016, Google | A linear model on hand-made crosses (wide, memorisation) plus an MLP on embeddings (deep, generalisation), trained jointly |
| DeepFM | 2017, Huawei | The wide part becomes a factorisation machine that shares the embeddings, so no hand-made crosses |
| DLRM | 2019, Meta | Explicit dot products between all pairs of embeddings, then an MLP |
| DIN | 2018, Alibaba | Attention over the user's past behaviours, weighted by relevance to the candidate item |
| DCN, AutoInt, MaskNet | 2017 onward | Cross layers or self-attention for higher-order interactions |

### Step by step

1. **Inputs.** Sparse features (user ID, item ID, category, city, device) and dense features (counts, prices, ages). Variable-length features (the list of the last 50 items clicked) are kept as lists.
2. **Embedding layer.** Each sparse feature value is looked up in an embedding table, giving a vector of 8 to 128 dimensions. Lists are pooled into one vector by a sum, a mean or, in DIN, an attention whose query is the candidate item.
3. **Interaction layer.** Concatenate (Wide and Deep), take pairwise dot products (DeepFM, DLRM) or apply cross layers (DCN).
4. **MLP.** Three to five fully connected layers.
5. **Output.** A sigmoid giving the click probability, trained with log loss. Production models usually have several heads (click, like, share, watch time, purchase) sharing the lower layers: **multi-task learning**, often with the MMoE architecture (Ma et al., 2018). The final score is a weighted combination of the heads.
6. **Train continuously.** These models are trained on a stream of fresh impressions, daily or in near real time, because both the catalogue and the tastes drift.

### How to use it

- Libraries: TensorFlow Recommenders and TorchRec (Meta) for production; `DeepCTR` and `DeepCTR-Torch` for trying all the architectures in an afternoon; NVIDIA Merlin for GPU pipelines.
- Data: impression logs with outcomes, tens of millions of rows at the very least.
- Knobs: embedding sizes, hashing of rare IDs, the list of features. The architecture is second-order: on a fair benchmark the models in the table above are within a fraction of a percent of each other.
- Watch **calibration** if the score feeds an auction, and **position bias**: items shown higher get more clicks whatever their quality, so position must be a training feature that is set to a constant at serving time.

### When to use it

- The ranking stage of a large product, when you have hundreds of millions of impressions, high-cardinality IDs, and sequences or content embeddings to exploit.
- When a GBDT ranker has plateaued and the missing signal is in IDs and behaviour sequences.
- When you need several objectives in one model.

### Strengths

- Learn interactions and representations automatically, from raw IDs.
- Absorb any modality: text, image and audio embeddings plug in as inputs.
- Multi-task, incremental training, and the best accuracy at scale.

### Weaknesses

- Data hungry. Below roughly ten million examples, trees usually win.
- Heavy infrastructure: embedding tables of hundreds of gigabytes, GPU or parameter-server training, online feature stores.
- Hard to debug and to explain.
- Small offline gains often do not survive an A/B test.

### Who uses it

- **Google Play**: Wide and Deep was deployed for app recommendation (Cheng et al., 2016).
- **Huawei App Store**: DeepFM (Guo et al., 2017).
- **Meta**: DLRM (Naumov et al., 2019) is the open-sourced form of the ads and feed ranking architecture.
- **Alibaba**: DIN (Zhou et al., 2018) and its successors in display advertising.
- **YouTube**: multi-task ranking with MMoE (Zhao et al., 2019).
- **ByteDance (TikTok)**: the Monolith paper (2022) describes a real-time training system built around this family.

## 10. item2vec: embeddings from sequences

### The idea

Treat a user session, a basket or a playlist as a **sentence** and the items as **words**, and run word2vec. Items that appear in the same contexts end up with nearby vectors.

### Step by step

1. Build sequences: sessions of clicks, baskets, playlists. Cut a session after 30 minutes of inactivity.
2. For each item in a sequence, take the items within a window around it as **positive** pairs.
3. Sample $$n$$ random items as **negatives** for each positive (negative sampling, with probability proportional to popularity to the power 0.75).
4. Train skip-gram: maximise $$\log \sigma(v_i^\top v_j')$$ for positive pairs and $$\log \sigma(-v_i^\top v_n')$$ for negatives.
5. Index the item vectors. To recommend, average the vectors of the user's recent items and retrieve the nearest neighbours.

### How to use it

- Library: `gensim` (`Word2Vec(sentences, sg=1, negative=10, window=5)`). It trains on hundreds of millions of events on a laptop.
- Knobs: window size (large for baskets, where order does not matter), vector size, number of negatives, sub-sampling of very popular items.

### When to use it

- You have sessions and no stable user identity: anonymous browsing, short visits.
- "Similar items" and "next in session" with almost no engineering.
- As pretrained item embeddings for a ranker.

### Strengths

- Extremely cheap for the quality obtained.
- Needs no user IDs.
- Easy to customise: Airbnb added the booked listing as a global context and negatives from the same market.

### Weaknesses

- No user representation of its own; averaging recent items is crude.
- No side features, so cold items have no vector.
- Order inside the window is ignored.

### Who uses it

- **Microsoft**: item2vec (Barkan and Koenigstein, 2016) was developed for the Windows store and Xbox music.
- **Airbnb**: listing embeddings for similar listings and search ranking (Grbovic and Cheng, KDD 2018 best paper, applied track).
- **Yahoo**: prod2vec on e-mail receipts for product ads (Grbovic et al., 2015).
- **Alibaba**: EGES (2018) runs the same skip-gram on random walks over the item graph of Taobao, adding side information for cold items.

## 11. Two-tower retrieval

*Deep dive, with code and an experiment: [Two-tower models]({% post_url 2026-12-31-two-tower-models %}).*

### The idea

Matrix factorisation with neural networks instead of lookup tables. A **user tower** maps everything known about the user and the context to a vector. An **item tower** maps everything known about the item to a vector of the same size. The score is their dot product. Because the two sides only meet at the end, all item vectors can be computed offline and indexed, and retrieval is a nearest neighbour search. It is the standard candidate generator of large systems.

### Step by step

1. **Training pairs**: (user and context, item) for each positive event, a click, a long watch, a purchase.
2. **User tower** $$u = f_\theta(\text{user ID, history, context})$$ and **item tower** $$v = g_\phi(\text{item ID, category, text embedding})$$, both small MLPs over embeddings, with L2-normalised outputs.
3. **In-batch negatives**: for a batch of $$B$$ pairs, compute the $$B \times B$$ matrix of scores. The diagonal holds the positives; the other items in the row serve as negatives. The loss is a softmax with temperature $$\tau$$:

   $$
   \mathcal{L} = -\frac{1}{B} \sum_{b=1}^{B} \log \frac{\exp(u_b^\top v_b / \tau)}{\sum_{b'=1}^{B} \exp(u_b^\top v_{b'} / \tau)}
   $$

4. **Correct the sampling bias**: popular items appear as in-batch negatives too often and get unfairly pushed down. Subtract $$\log p_j$$, the log of the item's sampling probability, from its score during training (Yi et al., 2019).
5. **Add hard negatives**: items that were retrieved but not clicked, or the top results of the previous model version.
6. **Index** all item vectors in an approximate nearest neighbour (ANN) structure.
7. **Serve**: run the user tower once per request, query the index for the top few hundred items, pass them to the ranker.

### Approximate nearest neighbour search

Exact search over 100 million vectors is too slow. ANN indexes trade a little recall for orders of magnitude in speed.

| Index | Principle | Libraries |
|---|---|---|
| HNSW | A layered proximity graph, greedy walk toward the query | `hnswlib`, FAISS, most vector databases |
| IVF with product quantisation | Cluster the vectors, search a few clusters, compress vectors to a few bytes | FAISS (Meta), ScaNN (Google) |
| Random projection trees | A forest of random splits | Annoy (Spotify) |

### How to use it

- Libraries: TensorFlow Recommenders (`tfrs.tasks.Retrieval`), TorchRec, or a hundred lines of PyTorch; FAISS, ScaNN or a vector database for the index.
- Knobs: the temperature (0.05 to 0.2 changes results a lot), batch size (it sets the number of negatives), the negative mix, the embedding dimension (64 to 256).
- Evaluate with Recall@K against held-out future interactions, **after** the ANN index, not before.

### When to use it

- Catalogues too large to score exhaustively: from about a million items up.
- You need side features in retrieval: cold items get a vector from their content, new users from their context.
- You want one retrieval model for several surfaces (home, search, notifications) by changing the context features.

### Strengths

- Scales to billions of items with millisecond latency.
- Handles cold start through features, unlike matrix factorisation.
- Item vectors are cached; only the user tower runs online.
- The embeddings are reusable everywhere.

### Weaknesses

- The dot product is a bottleneck: no feature of the user can interact with a feature of the item before the very end, so it is less accurate than a ranker. This is why it is a retrieval model.
- Sensitive to negative sampling; a naive setup mostly learns popularity.
- Index refresh, embedding versioning and tower consistency are real operational work.

### Who uses it

- **YouTube**: the 2016 paper (Covington et al.) introduced the deep candidate generation and ranking split; Yi et al. (2019) describe the two-tower model with sampling-bias correction.
- **Meta**: embedding-based retrieval in Facebook search (Huang et al., 2020), and two towers as a retrieval source for Instagram Explore (engineering blog, 2023). FAISS is Meta's library.
- **Pinterest**: PinnerSage and ItemSage for user and product embeddings.
- **Uber Eats** and **Etsy** have both published their two-tower retrieval systems (2023).
- **Spotify** open-sourced Annoy, the index behind its music recommendations for years, and later its successor Voyager.

## 12. Sequential models: GRU4Rec, SASRec, BERT4Rec

*Deep dive, with code and an experiment: [Sequential recommendation]({% post_url 2026-12-31-sequential-recommendation-models %}).*

### The idea

Matrix factorisation sees a user as a bag of items. But order carries information: someone who just bought a phone wants a case, not another phone. Sequential recommenders model the history as an ordered sequence and predict the **next item**, the same way a language model predicts the next word.

| Model | Year | Architecture | Training task |
|---|---|---|---|
| GRU4Rec | 2015 | Recurrent network (GRU) | Next item in the session, ranking loss |
| SASRec | 2018 | Transformer decoder, causal self-attention | Next item at every position |
| BERT4Rec | 2019 | Transformer encoder, bidirectional | Recover randomly masked items |

### Step by step (SASRec)

1. For each user, take the last $$n$$ items in chronological order (50 to 200), padding shorter histories.
2. Embed each item and add a **position embedding**.
3. Pass the sequence through a few **self-attention blocks** with a causal mask: position $$t$$ can only look at positions up to $$t$$. Each block is attention, a feed-forward layer, residual connections and layer normalisation.
4. The output at position $$t$$ is the user's state after $$t$$ items. Score a candidate by the dot product of that state with the candidate's embedding (the item embedding table is shared between input and output).
5. Train so that, at every position, the true next item scores higher than sampled negatives (binary cross-entropy in the original paper; a sampled softmax over many negatives works better).
6. At inference, take the output at the last position and retrieve the top $$K$$ items, by exhaustive scoring or through an ANN index. In effect it is a two-tower model whose user tower is a transformer.

GRU4Rec follows the same steps with a GRU in step 3. BERT4Rec masks random positions and predicts them from both sides, then appends a mask token at the end of the sequence to predict the next item.

### How to use it

- Libraries: `RecBole` implements all three and dozens more with a common evaluation protocol; Transformers4Rec (NVIDIA); or the original code, which is short.
- Knobs: sequence length, number of blocks (2 is common), number of heads, dimension, dropout, and above all the loss and the number of negatives.
- Add features by concatenating them to the item embedding (category, action type, time gap since the previous event).

### When to use it

- Session-based recommendation with anonymous users: the session is all you have.
- Domains where the next action depends strongly on the last few: e-commerce browsing, music, short video, "next basket".
- As the user encoder of a two-tower model or as a sequence feature of a ranker.

### Strengths

- Captures order, recency and intent shifts, which static embeddings miss.
- Needs no user ID, so it works for new and anonymous users from the second click.
- Attention weights show which past items drove the prediction.

### Weaknesses

- More expensive to train and serve than matrix factorisation.
- Benchmarks are fragile: with sampled evaluation metrics and untuned baselines, published rankings between these models have been shown to flip.
- Long histories (thousands of events) need special treatment: truncation, retrieval of relevant past events, or offline user embeddings.
- On data where order does not matter much, a tuned matrix factorisation is as good.

### Who uses it

- **Alibaba**: the Behaviour Sequence Transformer (BST, 2019) in Taobao ranking; BERT4Rec also comes from Alibaba researchers.
- **Pinterest**: PinnerFormer (2022) for long-term user embeddings and TransAct (2023) for real-time action sequences in the home feed ranker.
- **Gravity R&D**, a recommendation vendor, is where GRU4Rec was created (Hidasi et al.).
- **Amazon**: the hierarchical recurrent network (HRNN) behind Amazon Personalize (Ma et al., KDD 2020), since joined by transformer-based recipes.
- Sequence encoders are now a standard block inside the ranking models of most large platforms, including those of section 9.

## 13. Graph-based methods

### The idea

Users and items form a **bipartite graph** whose edges are interactions. Collaborative filtering is a statement about this graph: items two steps away from you (through a user who shares an item with you) are candidates. Graph methods use paths longer than two steps, either by walking the graph or by training a neural network on it.

### 13.1 Random walks

#### Step by step (Pixie, Pinterest)

1. Store the graph (pins and boards, or users and items) in memory as adjacency lists.
2. Take the user's recent items as **start nodes**, with weights by recency.
3. From each start node, run many short **random walks with restart**: step to a random neighbour, then to a random neighbour of that one, and return to the start node with some probability at each step.
4. **Count visits** per item across all walks.
5. Return the most visited items, boosting those reached from several start nodes.

No training. The graph is the model, and a new edge is used a second after it is written.

### 13.2 Graph neural networks

#### Step by step (LightGCN, the simplest)

1. Give each user and each item an embedding, layer 0.
2. **Propagate**: the layer $$l+1$$ embedding of a node is the normalised sum of the layer $$l$$ embeddings of its neighbours:

   $$
   e_u^{(l+1)} = \sum_{i \in \mathcal{N}_u} \frac{1}{\sqrt{\lvert \mathcal{N}_u \rvert \, \lvert \mathcal{N}_i \rvert}} \, e_i^{(l)}
   $$

   and symmetrically for items. No weight matrix, no non-linearity.

3. After $$L$$ layers (2 to 4), the final embedding is the **average over layers**.
4. Score with a dot product, train with the BPR loss of section 6.3.

**PinSage** (Pinterest) is the industrial version: node features (image and text embeddings) instead of ID embeddings, so it works on new items; neighbourhoods **sampled by random walks** instead of full adjacency, so it scales to billions of nodes; hard negatives in a max-margin loss; item embeddings computed offline in MapReduce and served through ANN search.

### How to use it

- Random walks: an in-memory graph and a few hundred lines of code.
- GNNs: PyTorch Geometric, DGL, or `RecBole` for LightGCN and its relatives.
- Knobs: walk length and count; number of layers (more than three or four over-smooths, everything looks like everything), neighbour sampling size.

### When to use it

- The product is naturally a graph: social networks, pins and boards, marketplaces with buyers, sellers and items.
- Very sparse data, where multi-hop paths give signal that two-hop co-occurrence lacks.
- Real-time retrieval without training (random walks).
- You have several node and edge types to combine (users, items, queries, shops).

### Strengths

- Uses higher-order connectivity, which helps sparse and long-tail items.
- Random walks are fresh, fast and need no training.
- GNNs with content features handle item cold start.
- Heterogeneous graphs unify many signals.

### Weaknesses

- GNN training at scale is hard engineering: sampling, distributed storage, long pipelines.
- Gains over a well-tuned two-tower or matrix factorisation model are often small.
- Graph walks amplify popularity: hubs are visited by everything.

### Who uses it

- **Pinterest**: Pixie (Eksombatchai et al., 2018) for real-time random-walk retrieval, and PinSage (Ying et al., 2018) on a graph of billions of pins.
- **Twitter (X)**: GraphJet for real-time graph recommendations (2016) and TwHIN heterogeneous graph embeddings (2022); the recommendation code open-sourced in 2023 shows graph-based candidate sources such as SimClusters and RealGraph.
- **Uber Eats**: GraphSAGE embeddings for dish and restaurant recommendation (engineering blog, 2019).
- **Alibaba**: EGES and the AliGraph platform.

## 14. Bandits and reinforcement learning

Everything above learns from logged data, and the logs only contain what the previous system chose to show. An item that was never shown has no clicks, so it is never shown: a **feedback loop**. Bandits break it by deliberately spending a little traffic on uncertain options.

### Step by step (in one paragraph)

At each request: observe the context, compute for each candidate an estimate of the reward **and** of the uncertainty of that estimate, play the candidate with the best optimistic score (UCB) or the best sampled score (Thompson sampling), observe the reward, update. The full treatment, with code and worked examples, is in the series: [classic bandits]({% post_url 2026-12-31-bandits-part-1-classic-algorithms %}), [contextual bandits]({% post_url 2026-12-31-bandits-part-2-contextual %}), [bandits in production]({% post_url 2026-12-31-bandits-part-3-production %}).

### When to use it

- Few arms and fast feedback: which image, which headline, which carousel, which of five rows on the home page.
- New items that need exposure to be evaluated (cold start as an exploration problem).
- In the re-ranking stage, on top of the ranker's scores.

### Strengths and weaknesses

- **For:** fixes the feedback loop, adapts online, strong theory, and exploration logs with known propensities make [off-policy evaluation]({% post_url 2026-12-31-deep-rl-part-7-off-policy-evaluation %}) possible.
- **Against:** exploration has a short-term cost, does not scale to millions of arms without structure, needs low-latency reward pipelines, and optimises the immediate reward only.

Full **reinforcement learning** goes one step further and optimises long-term satisfaction rather than the next click. It is used in a few very large systems and is hard to get right; see the production section of the [RL map]({% post_url 2026-12-31-reinforcement-learning-algorithms-overview %}).

### Who uses it

- **Yahoo**: LinUCB was designed for the news module of its front page (Li et al., 2010).
- **Netflix**: contextual bandits choose the artwork shown for each title.
- **Spotify**: the BaRT bandit organises the home page.
- **YouTube**: REINFORCE with off-policy correction as a candidate generator (Chen et al., 2019).

## 15. Generative retrieval and large language models

The newest family, still moving fast.

### The idea

Stop scoring items one by one. Give each item a short code made of a few tokens, its **semantic ID**, and train a sequence model to **generate** the code of the next item from the user's history, exactly as a language model generates the next word.

### Step by step (TIGER)

1. Compute a content embedding for each item with a pretrained text or multimodal encoder.
2. Quantise it with a residual-quantised VAE into a tuple of, say, 4 code words. Similar items share prefixes.
3. Rewrite each user's history as the sequence of the codes of their items.
4. Train an encoder-decoder transformer to generate the code of the next item.
5. At inference, beam search produces several codes, which map back to items.

Large language models are also used in three more modest ways, which are where most of the practical value is today: as **feature extractors** (text embeddings of items feeding any model above), as **data generators** (item descriptions, tags, synthetic queries), and as **conversational front ends** that turn a request in plain language into a query for a classical recommender.

### When to use it

- You are already at the frontier with a two-tower plus ranker stack and looking for the next gain.
- Rich content and many cold items, where shared code prefixes transfer knowledge.
- Conversational or search-like discovery.

### Strengths

- Unifies retrieval and ranking in one model, with no ANN index.
- Generalises to new items through their content codes.
- Benefits from the scaling laws and tooling of language models.

### Weaknesses

- Expensive to train and serve; latency is a serious constraint.
- Young: few independent reproductions, and results depend heavily on the quality of the IDs.
- Using a general LLM directly as the recommender is slow, costly, and biased toward popular and well-described items.

### Who uses it

- **Google** introduced TIGER (Rajput et al., 2023), and **YouTube** reported semantic IDs replacing random video IDs in ranking (Singh et al., 2024).
- **Meta** described generative recommenders trained on action sequences at very large scale (HSTU, Zhai et al., 2024).
- **Kuaishou** reported an end-to-end generative recommender in production (OneRec, 2025).
- **Netflix** described a foundation model for personalisation trained on interaction sequences (tech blog, 2025).

## 16. Who uses what

A summary of the cases cited above. All are public; all are what the company published, which is not necessarily everything it runs today.

| Company | Surface | Algorithm | Source |
|---|---|---|---|
| Amazon | Product pages, home | Item-to-item collaborative filtering | Linden et al. 2003; Smith and Linden 2017 |
| Netflix | Ratings era | SVD++ and RBM from the Netflix Prize | Tech blog 2012 |
| Netflix | Artwork | Contextual bandits | Tech blog 2017 |
| Netflix | Research baseline | EASE linear autoencoder | Steck 2019 |
| Spotify | Discover Weekly | Implicit matrix factorisation, audio models, Annoy | Engineering talks |
| Spotify | Home | BaRT contextual bandit | McInerney et al. 2018 |
| YouTube | Related videos (early) | Co-visitation item-to-item | Davidson et al. 2010 |
| YouTube | Home, watch next | Deep retrieval plus ranking, two-tower, MMoE | Covington 2016; Yi 2019; Zhao 2019 |
| Google Play | App recommendations | Wide and Deep | Cheng et al. 2016 |
| Meta | Ads | GBDT plus logistic regression, then DLRM | He et al. 2014; Naumov et al. 2019 |
| Meta | Instagram Explore | Two-tower retrieval, multi-task ranking | Engineering blog 2023 |
| Pinterest | Home feed, related pins | Pixie random walks, PinSage, PinnerFormer, TransAct | KDD and WWW papers 2018 to 2023 |
| Alibaba | Taobao, display ads | EGES, DIN, BST | KDD papers 2018, 2019 |
| Airbnb | Search, similar listings | GBDT then neural ranking, listing embeddings | Grbovic 2018; Haldar 2019 |
| Criteo | Ad click prediction | Field-aware factorisation machines | Juan et al. 2017 |
| Huawei | App store | DeepFM | Guo et al. 2017 |
| Microsoft | Bing ranking; store | LambdaMART; item2vec | Burges 2010; Barkan 2016 |
| Twitter (X) | Timeline | GraphJet, SimClusters, TwHIN, neural heavy ranker | Papers and 2023 open-source release |
| Uber Eats | Restaurant and dish recommendations | GraphSAGE, two-tower | Engineering blog 2019, 2023 |
| ByteDance | Short video feed | Real-time deep CTR models | Monolith paper 2022 |
| Yahoo | Front page news | LinUCB | Li et al. 2010 |
| Pandora | Radio | Content-based, Music Genome Project | Company documentation |

Three things stand out.

- **Nobody runs one algorithm.** Every system in the table is a funnel with several retrieval sources feeding one ranker.
- **Old methods do not retire.** Item-to-item CF from 2003 and popularity are still candidate sources at companies that also train transformers.
- **The published architecture follows the size of the data.** kNN and matrix factorisation at millions of interactions, GBDT rankers at hundreds of millions, deep models at billions.

## 17. Choosing: a decision guide

| Your situation | Start with | Then add |
|---|---|---|
| No data yet | Popularity by segment, content-based similarity | Logging of impressions and clicks, from day one |
| Under 100 thousand interactions | Item-kNN, content-based | A few hand-tuned rules |
| Millions of interactions, IDs only | Item-kNN and implicit ALS or EASE | A GBDT ranker on top |
| Rich context (time, device, query) | GBDT ranker, or factorisation machines | Deep CTR model when data allows |
| Anonymous sessions | item2vec, then SASRec or GRU4Rec | Session features in the ranker |
| Many new items every day | Content embeddings, two-tower with item features | A bandit to give new items exposure |
| Catalogue above a million items | Two-tower with ANN index | Several retrieval sources |
| Hundreds of millions of impressions | Deep multi-task ranker | Sequence features, real-time training |
| Naturally a graph | Random walks | A GNN with content features |
| A handful of options, fast feedback | Contextual bandit | Off-policy evaluation |
| Explanations required | Item-kNN, content-based, GBDT | Nothing opaque |

Rules of thumb:

- **Climb the ladder one rung at a time**: popularity, item-kNN, matrix factorisation, GBDT ranker, two-tower, deep ranker. Each rung is the baseline for the next, and many teams should stop at the fourth.
- **Retrieval decides what can be shown, ranking decides what is shown.** A better ranker cannot fix candidates that are missing.
- **Data and features beat architecture.** A fresher feature or a cleaner label is usually worth more than a new model.

## 18. Evaluation and practical advice

### Offline metrics

Hold out the **most recent** interactions of each user (split by time, never at random, or the model trains on the future), produce a top-$$K$$ list, and compare.

| Metric | Question it answers |
|---|---|
| Recall@K | Of the items the user went on to consume, what share is in the top $$K$$? The retrieval metric. |
| Precision@K | What share of the top $$K$$ was consumed? |
| NDCG@K | Are the relevant items near the top? The ranking metric. |
| MRR | How far down is the first relevant item? |
| AUC, log loss | Is the click probability well ordered and well calibrated? For CTR models. |
| Coverage, diversity, novelty | How much of the catalogue is recommended, how varied a list is, how unexpected. |

NDCG discounts each relevant item by the log of its position. With relevant items at ranks 1 and 3 of a list, and two relevant items in total:

$$
\text{DCG} = \frac{1}{\log_2 2} + \frac{1}{\log_2 4} = 1.5, \qquad \text{IDCG} = \frac{1}{\log_2 2} + \frac{1}{\log_2 3} = 1.63, \qquad \text{NDCG} = \frac{1.5}{1.63} = 0.92
$$

### What matters more than the algorithm

1. **Offline metrics are a filter, not a verdict.** They measure the ability to predict what the old system got users to click. Only an A/B test on a business metric (retention, revenue, time well spent) tells you whether a model is better.
2. **Log impressions, not only clicks.** Without knowing what was shown and at which position, you have no negatives and no way to correct position bias.
3. **Always compare with popularity and item-kNN**, tuned. If your neural model does not beat them, it is not ready.
4. **Watch the feedback loop.** The model trains on data that its predecessor generated. Keep a small exploration budget and monitor catalogue coverage.
5. **Filter before you rank.** Out of stock, already bought, not available in the country: business rules remove more bad recommendations than any model.
6. **Freshness is a feature.** Retraining daily instead of weekly, or using real-time user features, is often the largest gain available.
7. **Do not optimise clicks alone.** Click-through is easy to raise with clickbait. Blend in longer-term signals: completion, repeat purchase, explicit feedback.

## References

- Linden, Smith, York. *Amazon.com Recommendations: Item-to-Item Collaborative Filtering*. IEEE Internet Computing, 2003.
- Koren, Bell, Volinsky. *Matrix Factorization Techniques for Recommender Systems*. IEEE Computer, 2009.
- Hu, Koren, Volinsky. *Collaborative Filtering for Implicit Feedback Datasets*. ICDM, 2008.
- Rendle et al. *BPR: Bayesian Personalized Ranking from Implicit Feedback*. UAI, 2009.
- Rendle. *Factorization Machines*. ICDM, 2010.
- Burges. *From RankNet to LambdaRank to LambdaMART: An Overview*. Microsoft Research, 2010.
- Cheng et al. *Wide and Deep Learning for Recommender Systems*. 2016.
- Covington, Adams, Sargin. *Deep Neural Networks for YouTube Recommendations*. RecSys, 2016.
- Yi et al. *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*. RecSys, 2019.
- Naumov et al. *Deep Learning Recommendation Model for Personalization and Recommendation Systems*. 2019.
- Kang, McAuley. *Self-Attentive Sequential Recommendation*. ICDM, 2018.
- Ying et al. *Graph Convolutional Neural Networks for Web-Scale Recommender Systems*. KDD, 2018.
- He et al. *LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation*. SIGIR, 2020.
- Steck. *Embarrassingly Shallow Autoencoders for Sparse Data*. WWW, 2019.
- Ferrari Dacrema, Cremonesi, Jannach. *Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches*. RecSys, 2019.
- Rajput et al. *Recommender Systems with Generative Retrieval*. NeurIPS, 2023.
- Aggarwal. *Recommender Systems: The Textbook*. Springer, 2016.

Start at the bottom of the ladder. A popularity list and an item-to-item table, served behind a clean log of impressions, is a real recommender system, and it is the foundation every model above is built on.
