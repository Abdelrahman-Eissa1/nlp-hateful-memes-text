"""Assignment 2: word vectors, a neural network in NumPy and n-gram language models.

Our implementations of the graded functions. The course notebook supplied the data loading,
the pretrained fastText vectors, the training loop and the leaderboard; those are not included here.
"""
from collections import Counter

import numpy as np


# ------------------------------------------------------------------------
# Task 1.1 — AUROC
# ------------------------------------------------------------------------
def auroc(y_true, scores):
    """Fraction of (positive, negative) pairs ranked correctly; ties count one half."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    return float(wins.mean())

# ------------------------------------------------------------------------
# Task 2.1 — Co-occurrence counts and PPMI
# ------------------------------------------------------------------------
def cooccurrence_matrix(tokenized_docs, vocab_index, window=4):
    """Symmetric word-context counts within +-window positions, (N, N) float array."""
    N = len(vocab_index)
    counts = np.zeros((N, N), dtype=float)
    for doc in tokenized_docs:
        ids = [vocab_index.get(tok) for tok in doc]
        L = len(ids)
        for i, v in enumerate(ids):
            if v is None:
                continue
            end = min(L, i + window + 1)
            for j in range(i + 1, end):
                c = ids[j]
                if c is not None:
                    counts[v, c] += 1.0
                    counts[c, v] += 1.0
    return counts


def ppmi_matrix(counts):
    """Positive pointwise mutual information (log base 2) of a count matrix."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    ppmi = np.zeros_like(counts, dtype=float)
    if total == 0:
        return ppmi
    p_vc = counts / total
    p_v = p_vc.sum(axis=1, keepdims=True)
    p_c = p_vc.sum(axis=0, keepdims=True)
    expected = p_v * p_c
    mask = counts > 0
    pmi = np.log2(p_vc[mask] / expected[mask])
    ppmi[mask] = np.maximum(pmi, 0.0)
    return ppmi

# ------------------------------------------------------------------------
# Task 2.2 — Cosine similarity and nearest neighbours
# ------------------------------------------------------------------------
def cosine(u, v):
    """Cosine similarity of two 1-D arrays; 0.0 if either has norm zero."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    norm_u = np.linalg.norm(u)
    norm_v = np.linalg.norm(v)
    if norm_u == 0.0 or norm_v == 0.0:
        return 0.0
    return float(np.dot(u, v) / (norm_u * norm_v))


def nearest_neighbours(word, matrix, words, k=10):
    """The k most similar words to `word` as (word, cosine) pairs, most similar first."""
    try:
        idx = words.index(word)
    except ValueError:
        return []
    matrix = np.asarray(matrix, dtype=float)
    norms = np.linalg.norm(matrix, axis=1)
    sims = np.zeros(len(words), dtype=float)
    query_norm = norms[idx]
    if query_norm > 0.0:
        dots = matrix @ matrix[idx]
        denom = norms * query_norm
        valid = denom > 0.0
        sims[valid] = dots[valid] / denom[valid]
    sims[idx] = -np.inf
    order = np.argsort(-sims, kind="stable")
    return [(words[i], float(sims[i])) for i in order if i != idx][:max(k, 0)]

# ------------------------------------------------------------------------
# Task 2.3 — The skip-gram negative-sampling loss
# ------------------------------------------------------------------------
def sgns_loss_and_grads(e_v, u_c, U_neg):
    """Negative-sampling loss of one (word, context, k negatives) example and its gradients."""
    e_v = np.asarray(e_v, dtype=float)
    u_c = np.asarray(u_c, dtype=float)
    U_neg = np.asarray(U_neg, dtype=float)
    s_pos = float(np.dot(e_v, u_c))
    s_neg = U_neg @ e_v
    loss = float(np.logaddexp(0.0, -s_pos) + np.logaddexp(0.0, s_neg).sum())
    p_pos = 1.0 / (1.0 + np.exp(-s_pos)) if s_pos >= 0 else np.exp(s_pos) / (1.0 + np.exp(s_pos))
    p_neg = np.empty_like(s_neg, dtype=float)
    pos_mask = s_neg >= 0
    p_neg[pos_mask] = 1.0 / (1.0 + np.exp(-s_neg[pos_mask]))
    exp_neg = np.exp(s_neg[~pos_mask])
    p_neg[~pos_mask] = exp_neg / (1.0 + exp_neg)
    grad_pos = p_pos - 1.0
    grad_e_v = grad_pos * u_c + U_neg.T @ p_neg
    grad_u_c = grad_pos * e_v
    grad_U_neg = np.outer(p_neg, e_v)
    return loss, grad_e_v, grad_u_c, grad_U_neg

# ------------------------------------------------------------------------
# Task 2.4 — One vector per meme
# ------------------------------------------------------------------------
def average_vector(tokens, vectors, dim):
    """Mean of the known token vectors; zeros if no token is known."""
    known = [vectors[tok] for tok in tokens if tok in vectors]
    if not known:
        return np.zeros(dim, dtype=float)
    return np.mean(known, axis=0, dtype=float)

# ------------------------------------------------------------------------
# Task 3.1 — Forward pass and a stable loss
# ------------------------------------------------------------------------
def forward(params, X):
    """Forward pass; returns {"A", "H", "z", "p"}."""
    X = np.asarray(X, dtype=float)
    A = X @ params["W1"] + params["b1"]
    H = np.maximum(0.0, A)
    z = H @ params["W2"] + params["b2"]
    p = np.empty_like(z, dtype=float)
    pos = z >= 0
    p[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    p[~pos] = exp_z / (1.0 + exp_z)
    return {"A": A, "H": H, "z": z, "p": p}


def bce_loss(z, y):
    """Mean binary cross-entropy computed from logits, stable for any z."""
    z = np.asarray(z, dtype=float)
    y = np.asarray(y, dtype=float)
    losses = np.logaddexp(0.0, z) - y * z
    return float(np.mean(losses))

# ------------------------------------------------------------------------
# Task 3.2 — Backward pass
# ------------------------------------------------------------------------
def backward(params, cache, X, y, l2=0.0):
    """Gradients of mean BCE + l2/2 * (|W1|^2 + |W2|^2) with respect to every parameter."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = X.shape[0]
    dz = (cache["p"] - y) / n
    grad_W2 = cache["H"].T @ dz + l2 * params["W2"]
    grad_b2 = np.array([dz.sum()], dtype=float)
    dH = np.outer(dz, params["W2"])
    dA = dH * (cache["A"] > 0)
    grad_W1 = X.T @ dA + l2 * params["W1"]
    grad_b1 = dA.sum(axis=0)
    return {"W1": grad_W1, "b1": grad_b1, "W2": grad_W2, "b2": grad_b2}

# ------------------------------------------------------------------------
# Task 3.3 — Gradient step and early stopping
# ------------------------------------------------------------------------
def sgd_update(params, grads, lr):
    """New parameter dictionary after one gradient step; the inputs stay unchanged."""
    return {k: params[k] - lr * grads[k] for k in params}


def should_stop(dev_history, patience):
    """True if the best dev value lies at least `patience` epochs back."""
    if len(dev_history) == 0:
        return False
    best_epoch = int(np.argmax(dev_history))
    epochs_since_best = (len(dev_history) - 1) - best_epoch
    return bool(epochs_since_best >= patience)

# ------------------------------------------------------------------------
# Task 4.1 — n-gram counts and Laplace smoothing
# ------------------------------------------------------------------------
def ngram_counts(tokenized_docs):
    """(unigrams, bigrams, contexts): Counters over the padded documents."""
    unigrams = Counter()
    bigrams = Counter()
    contexts = Counter()
    for doc in tokenized_docs:
        padded = ["<bos>", *doc, "<eos>"]
        for prev, word in zip(padded[:-1], padded[1:]):
            unigrams[word] += 1
            bigrams[(prev, word)] += 1
            contexts[prev] += 1
    return unigrams, bigrams, contexts


def laplace_logprob(prev, word, lm, delta=1.0):
    """log P(word | prev) with add-delta smoothing; log P(word) if prev is None."""
    V = lm["V"]
    if prev is None:
        num = lm["unigrams"][word] + delta
        denom = sum(lm["unigrams"].values()) + delta * V
    else:
        num = lm["bigrams"][(prev, word)] + delta
        denom = lm["contexts"][prev] + delta * V
    return float(np.log(num / denom))


def text_logprob(tokens, lm, delta=1.0, order=2):
    """log P of a whole text, padded with <bos> and <eos>, under the unigram or bigram model."""
    padded = ["<bos>", *tokens, "<eos>"]
    total_logprob = 0.0
    for prev, word in zip(padded[:-1], padded[1:]):
        context = prev if order == 2 else None
        total_logprob += laplace_logprob(context, word, lm, delta=delta)
    return float(total_logprob)


# ------------------------------------------------------------------------
# Task 4.2 — Two language models as one classifier
# ------------------------------------------------------------------------
def log_prior_ratio(y):
    """log(n_1 / n_0) of the training labels."""
    y_arr = np.asarray(y)
    n_1 = np.sum(y_arr == 1)
    n_0 = np.sum(y_arr == 0)
    return float(np.log(n_1 / n_0))


def class_lm_score(tokens, lm_hate, lm_not, prior, delta=1.0, order=2):
    """Log-odds that the text is hateful under the two class language models."""
    logprob_hate = text_logprob(tokens, lm_hate, delta=delta, order=order)
    logprob_not = text_logprob(tokens, lm_not, delta=delta, order=order)
    return float(logprob_hate - logprob_not + prior)
