import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

K = 10            # length of recommendation list
MIN_RATINGS = 5   # ignore movies with very few ratings (noise)
LIKE = 4.0        # rating >= LIKE counts as "liked"/relevant

# ---------------------------------------------------------------- data
ratings = pd.read_csv("datasets/ratings.csv")
movies = pd.read_csv("datasets/movies.csv")
tags = pd.read_csv("datasets/tags.csv")

counts = ratings.movieId.value_counts()
ratings = ratings[ratings.movieId.isin(counts[counts >= MIN_RATINGS].index)]

# temporal split: newest 20% of every user's ratings go to the test set
ratings = ratings.sort_values(["userId", "timestamp"])
rank = ratings.groupby("userId").cumcount()
size = ratings.groupby("userId").movieId.transform("size")
is_test = rank >= (size * 0.8).astype(int)
train, test = ratings[~is_test], ratings[is_test]

users = np.sort(ratings.userId.unique())
items = np.sort(ratings.movieId.unique())
u_idx = {u: i for i, u in enumerate(users)}
i_idx = {m: i for i, m in enumerate(items)}
title = movies.set_index("movieId").title

R = np.zeros((len(users), len(items)), dtype=np.float32)          # user x item ratings (0 = unknown)
R[train.userId.map(u_idx), train.movieId.map(i_idx)] = train.rating
rated = R > 0
user_mean = R.sum(1) / np.maximum(rated.sum(1), 1)
Rc = np.where(rated, R - user_mean[:, None], 0).astype(np.float32)  # mean-centred ratings

# ---------------------------------------------------------------- models
# 1. content-based: item feature vectors from genres + tags
meta = movies.set_index("movieId").reindex(items)
tag_text = tags.groupby("movieId").tag.apply(lambda t: " ".join(t.str.lower())).reindex(items).fillna("")
docs = meta.genres.str.replace("|", " ").str.replace("-", "") + " " + tag_text
item_vec = TfidfVectorizer(token_pattern=r"[a-zA-Z]+").fit_transform(docs)


def content_scores(u):
    profile = Rc[u] @ item_vec                      # liked movies pull the profile, disliked push it away
    return cosine_similarity(np.asarray(profile).reshape(1, -1), item_vec).ravel()


# 2. user-based CF
user_sim = cosine_similarity(Rc)
np.fill_diagonal(user_sim, 0)


def user_cf_scores(u, k=30):
    nn = np.argsort(-user_sim[u])[:k]
    return user_sim[u, nn] @ Rc[nn] / (np.abs(user_sim[u, nn]).sum() + 1e-9)


# 3. item-based CF: two movies are similar if the same people watched them (implicit feedback)
item_sim = cosine_similarity(rated.T.astype(np.float32)).astype(np.float32)
np.fill_diagonal(item_sim, 0)


def item_cf_scores(u):
    liked = (R[u] >= LIKE).astype(np.float32)   # sum of similarities to the movies the user liked
    return liked @ item_sim


# 4. hybrid
def minmax(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-9)


def hybrid_scores(u, w=0.7):
    return w * minmax(item_cf_scores(u)) + (1 - w) * minmax(content_scores(u))


# 5. popularity baseline (Bayesian average so 2 x 5-star movies don't win)
n_r = rated.sum(0)
avg = R.sum(0) / np.maximum(n_r, 1)
C, m = avg[n_r > 0].mean(), 20
popularity = (n_r * avg + m * C) / (n_r + m)


def popular_scores(u):
    return popularity.copy()


# 6. popular in the user's favourite genre
genre_of = meta.genres.str.split("|")


def fav_genre(u):
    liked = items[R[u] >= LIKE]
    g = genre_of.loc[liked].explode().value_counts()
    return g.index[0] if len(g) else None


def genre_scores(u):
    g = fav_genre(u)
    in_genre = genre_of.apply(lambda gs: g in gs).values if g else np.ones(len(items), bool)
    return popularity + in_genre * 10


MODELS = {
    "Content-based": content_scores,
    "User-based CF": user_cf_scores,
    "Item-based CF": item_cf_scores,
    "Hybrid (0.7 CF + 0.3 content)": hybrid_scores,
    "Popular (baseline)": popular_scores,
    "Top in favourite genre": genre_scores,
}


def recommend(u, fn, k=K):
    s = fn(u).astype(float)
    s[rated[u]] = -np.inf                       # never recommend already-seen movies
    return np.argsort(-s)[:k]


# ---------------------------------------------------------------- evaluation
relevant = test[test.rating >= LIKE].groupby("userId").movieId.apply(lambda s: {i_idx[m] for m in s})
eval_users = [u_idx[u] for u in relevant.index]


def evaluate(fn):
    P, Rr, N, H, shown = [], [], [], [], set()
    for u in eval_users:
        rec = recommend(u, fn)
        rel = relevant[users[u]]
        hits = [1 if i in rel else 0 for i in rec]
        dcg = sum(h / np.log2(p + 2) for p, h in enumerate(hits))
        idcg = sum(1 / np.log2(p + 2) for p in range(min(len(rel), K)))
        P.append(sum(hits) / K)
        Rr.append(sum(hits) / len(rel))
        N.append(dcg / idcg)
        H.append(1 if sum(hits) else 0)
        shown.update(rec)
    return np.mean(P), np.mean(Rr), np.mean(N), np.mean(H), len(shown) / len(items)


lines = [
    f"Dataset: {len(ratings)} ratings, {len(users)} users, {len(items)} movies (>= {MIN_RATINGS} ratings)",
    f"Train {len(train)} / Test {len(test)} ratings, evaluated users: {len(eval_users)}",
    "",
    f"{'Model':32}{'P@10':>8}{'R@10':>8}{'NDCG@10':>9}{'Hit@10':>8}{'Coverage':>10}",
]
for name, fn in MODELS.items():
    p, r, n, h, c = evaluate(fn)
    lines.append(f"{name:32}{p:8.3f}{r:8.3f}{n:9.3f}{h:8.3f}{c:10.1%}")

# ---------------------------------------------------------------- demo
demo_user = u_idx[1]
lines += ["", f"Demo - user 1 (favourite genre: {fav_genre(demo_user)}), top liked movies:"]
lines += ["   " + title[items[i]] for i in np.argsort(-R[demo_user])[:5]]
for name in ["Hybrid (0.7 CF + 0.3 content)", "Popular (baseline)"]:
    lines += ["", f"{name} recommendations for user 1:"]
    lines += ["   " + title[items[i]] for i in recommend(demo_user, MODELS[name], 5)]

seed = i_idx[1]  # Toy Story
lines += ["", f"'Also liked with' {title[1]} (item-based CF):"]
lines += ["   " + title[items[i]] for i in np.argsort(-item_sim[seed])[:5]]

report = "\n".join(lines)
print(report)
with open("results.txt", "w", encoding="utf-8") as f:
    f.write(report + "\n")
