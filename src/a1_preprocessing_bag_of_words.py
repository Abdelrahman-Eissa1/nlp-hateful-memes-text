"""Assignment 1: text preprocessing and bag-of-words classification (Hateful Memes, text only).

Our implementations of the graded functions. The course notebook supplied the data loading,
the test cells and the plotting; those are not included here.
"""
import re
from collections import Counter

import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from scipy.sparse import csr_matrix
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

SEED = 42
OOV_TOKEN = "<oov>"


# ------------------------------------------------------------------------
# Task 2.1 — Label distribution and the majority baseline
# ------------------------------------------------------------------------
def label_distribution(df):
    """Return {0: n_not_hateful, 1: n_hateful} for the given DataFrame."""
    counts = df["label"].value_counts()
    return {
        0: int(counts.get(0, 0)),
        1: int(counts.get(1, 0))
    }


def majority_baseline_accuracy(df_train, df_eval):
    """Accuracy on df_eval when always predicting the majority class of df_train."""
    dist = label_distribution(df_train)
    majority_class = 1 if dist[1] > dist[0] else 0
    return float((df_eval["label"] == majority_class).mean())

# ------------------------------------------------------------------------
# Task 2.2 — Which words point at which class?
# ------------------------------------------------------------------------
def class_association(df, alpha=1.0, min_total_count=10):
    """Words ranked by how much more often they occur in hateful vs non-hateful texts."""
    c0 = Counter()
    c1 = Counter()
    
    # 1. Count occurrences of each word in both classes
    for text in df[df["label"] == 0]["text"]:
        c0.update(text.lower().split())
    for text in df[df["label"] == 1]["text"]:
        c1.update(text.lower().split())
        
    all_words = set(c0.keys()) | set(c1.keys())
    N = len(all_words)
    total_0 = sum(c0.values())
    total_1 = sum(c1.values())
    
    # 2. Compute smoothed relative frequency ratio
    rows = []
    for w in all_words:
        cnt0 = c0[w]
        cnt1 = c1[w]
        if cnt0 + cnt1 >= min_total_count:
            p1 = (cnt1 + alpha) / (total_1 + alpha * N)
            p0 = (cnt0 + alpha) / (total_0 + alpha * N)
            score = p1 / p0
            rows.append({"word": w, "count_0": cnt0, "count_1": cnt1, "score": score})
            
    # 3. Create DataFrame and sort descending by score
    res_df = pd.DataFrame(rows).set_index("word")
    res_df = res_df.sort_values(by="score", ascending=False)
    return res_df[["count_0", "count_1", "score"]]

# ------------------------------------------------------------------------
# Task 2.3 — Same text, opposite label
# ------------------------------------------------------------------------
def conflicting_texts(df):
    """Count the texts that occur with both labels."""
    groups = {}
    for text, label in zip(df["text"], df["label"]):
        clean_text = text.strip().lower()
        groups.setdefault(clean_text, []).append(label)
        
    n_distinct_texts = len(groups)
    n_conflicting_texts = 0
    n_conflicting_docs = 0
    
    for clean_text, labels in groups.items():
        if len(set(labels)) > 1:
            n_conflicting_texts += 1
            n_conflicting_docs += len(labels)
            
    return {
        "n_distinct_texts": n_distinct_texts,
        "n_conflicting_texts": n_conflicting_texts,
        "n_conflicting_docs": n_conflicting_docs,
    }

# ------------------------------------------------------------------------
# Task 3.1 — Normalization
# ------------------------------------------------------------------------
URL_PATTERN = r"https?://\S+|www\.\S+"


NUMBER_PATTERN = r"\d+(?:[.,]\d+)*"


def normalize_text(text):
    """Lowercase, replace URLs and numbers, drop punctuation, collapse whitespace."""
    text = text.lower()
    text = re.sub(URL_PATTERN, " <url> ", text)
    text = re.sub(NUMBER_PATTERN, " <num> ", text)
    text = re.sub(r"[^a-z0-9\s<>]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ------------------------------------------------------------------------
# Task 3.2 — Tokenization and stop words
# ------------------------------------------------------------------------
STOPWORDS = set(stopwords.words("english"))


def tokenize(text):
    """Normalize the text and split it into a list of tokens."""
    clean = normalize_text(text)
    return clean.split()


def remove_stopwords(tokens):
    """Return the tokens that are not English stop words."""
    return [tok for tok in tokens if tok not in STOPWORDS]

# ------------------------------------------------------------------------
# Task 3.3 — Stemming and lemmatization
# ------------------------------------------------------------------------
stemmer = PorterStemmer()


lemmatizer = WordNetLemmatizer()


def stem_tokens(tokens):
    """Apply the Porter stemmer to every token."""
    return [stemmer.stem(tok) for tok in tokens]


def lemmatize_tokens(tokens):
    """Apply the WordNet lemmatizer to every token."""
    return [lemmatizer.lemmatize(tok) for tok in tokens]

# ------------------------------------------------------------------------
# Task 3.4 — Compare the pipelines
# ------------------------------------------------------------------------
def preprocess(text, remove_stops=False, mode="none"):
    """Full preprocessing chain. mode is one of "none", "stem", "lemma"."""
    tokens = tokenize(text)
    if remove_stops:
        tokens = remove_stopwords(tokens)
    if mode == "stem":
        tokens = stem_tokens(tokens)
    elif mode == "lemma":
        tokens = lemmatize_tokens(tokens)
    return tokens


PIPELINES = {
    "raw":        dict(remove_stops=False, mode="none"),
    "no_stop":    dict(remove_stops=True,  mode="none"),
    "stemmed":    dict(remove_stops=True,  mode="stem"),
    "lemmatized": dict(remove_stops=True,  mode="lemma"),
}

# ------------------------------------------------------------------------
# Task 4.1 — Build the dictionary
# ------------------------------------------------------------------------
def build_dictionary(tokenized_docs, min_count=2, max_size=None):
    """Build a token -> index mapping from tokenized training documents."""
    counts = Counter()
    for doc in tokenized_docs:
        counts.update(doc)
    kept = [tok for tok, count in counts.items() if count >= min_count]
    kept.sort(key=lambda tok: (-counts[tok], tok))
    if max_size is not None:
        kept = kept[:max_size]
    vocab = {OOV_TOKEN: 0}
    for idx, tok in enumerate(kept, start=1):
        vocab[tok] = idx
    return vocab


def oov_rate(tokenized_docs, vocabulary):
    """Fraction of token occurrences that are not in the dictionary."""
    total_tokens = sum(len(doc) for doc in tokenized_docs)
    if total_tokens == 0:
        return 0.0
    n_oov = sum(1 for doc in tokenized_docs for tok in doc if tok not in vocabulary)
    return float(n_oov / total_tokens)

# ------------------------------------------------------------------------
# Task 4.2 — Term weighting, by hand
# ------------------------------------------------------------------------
def term_counts(doc):
    """Counter of token -> number of occurrences, for a single tokenized document."""
    return Counter(doc)


def document_frequencies(docs):
    """Counter of token -> number of documents containing it."""
    df_counter = Counter()
    for doc in docs:
        df_counter.update(set(doc))
    return df_counter


def idf(docs):
    """Dict of token -> log(M / df), with M the number of documents."""
    M = len(docs)
    df_counts = document_frequencies(docs)
    return {tok: float(np.log(M / count)) for tok, count in df_counts.items()}

# ------------------------------------------------------------------------
# Task 4.3 — The document-word matrix
# ------------------------------------------------------------------------
def build_matrix(tokenized_docs, vocabulary, idf_values=None):
    """Build the sparse document-word matrix (tf, or tf-idf if idf_values is given)."""
    idx_to_tok = {idx: tok for tok, idx in vocabulary.items()}
    rows = []
    cols = []
    data = []
    
    for row_idx, doc in enumerate(tokenized_docs):
        tc = Counter(doc)
        col_counts = Counter()
        for tok, count in tc.items():
            if tok in vocabulary:
                col_counts[vocabulary[tok]] += count
            else:
                col_counts[0] += count
                
        for col_idx, count in col_counts.items():
            tf = np.log(1.0 + count)
            if idf_values is None:
                val = tf
            else:
                tok = idx_to_tok[col_idx]
                val = tf * idf_values.get(tok, 0.0)
                
            if val != 0.0:
                rows.append(row_idx)
                cols.append(col_idx)
                data.append(val)
                
    matrix_shape = (len(tokenized_docs), len(vocabulary))
    return csr_matrix((data, (rows, cols)), shape=matrix_shape, dtype=float)

# ------------------------------------------------------------------------
# Task 4.4 — BM25
# ------------------------------------------------------------------------
def bm25_term_factor(tc, doc_len, avgdl, k1=1.5, b=0.75):
    """The saturating, length-normalized term factor of BM25."""
    if tc == 0:
        return 0.0
    len_norm = 1.0 - b + b * (doc_len / avgdl)
    denom = k1 * len_norm + tc
    return float((k1 + 1.0) * tc / denom)


def build_bm25_matrix(tokenized_docs, vocabulary, idf_values, k1=1.5, b=0.75):
    """Document-word matrix weighted with BM25."""
    idx_to_tok = {idx: tok for tok, idx in vocabulary.items()}
    doc_lens = [len(doc) for doc in tokenized_docs]
    avgdl = sum(doc_lens) / len(tokenized_docs) if tokenized_docs else 1.0
    
    rows = []
    cols = []
    data = []
    
    for row_idx, doc in enumerate(tokenized_docs):
        doc_len = len(doc)
        tc = Counter(doc)
        col_counts = Counter()
        for tok, count in tc.items():
            if tok in vocabulary:
                col_counts[vocabulary[tok]] += count
            else:
                col_counts[0] += count
                
        for col_idx, count in col_counts.items():
            factor = bm25_term_factor(count, doc_len, avgdl, k1=k1, b=b)
            tok_name = idx_to_tok[col_idx]
            val = factor * idf_values.get(tok_name, 0.0)
            if val != 0.0:
                rows.append(row_idx)
                cols.append(col_idx)
                data.append(val)
                
    matrix_shape = (len(tokenized_docs), len(vocabulary))
    return csr_matrix((data, (rows, cols)), shape=matrix_shape, dtype=float)

# ------------------------------------------------------------------------
# Task 5.1 — Train and evaluate a classifier
# ------------------------------------------------------------------------
def evaluate(model, X, y):
    """Return accuracy, precision, recall and F1 (positive class = 1) as a dict."""
    y_pred = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y, y_pred, pos_label=1, zero_division=0)),
    }

# ------------------------------------------------------------------------
# Task 5.3 — What did the model learn, and why did it say that?
# ------------------------------------------------------------------------
def top_weighted_words(model, vocabulary, n=15):
    """The n most positive and n most negative model weights, as a DataFrame."""
    idx_to_word = {i: w for w, i in vocabulary.items()}
    weights = model.coef_[0]
    sorted_indices = np.argsort(weights)
    neg_indices = sorted_indices[:n]
    pos_indices = sorted_indices[-n:]
    combined = list(set(pos_indices) | set(neg_indices))
    combined.sort(key=lambda i: weights[i], reverse=True)
    return pd.DataFrame({
        "word": [idx_to_word[i] for i in combined],
        "weight": [float(weights[i]) for i in combined],
    })


def explain_prediction(model, vocabulary, x_row):
    """Per-word contributions to one prediction, as a DataFrame sorted by contribution."""
    idx_to_word = {i: w for w, i in vocabulary.items()}
    x_csr = x_row.tocsr()
    non_zero_cols = x_csr.indices
    values = x_csr.data
    weights = model.coef_[0]
    rows = []
    for col_idx, val in zip(non_zero_cols, values):
        if val != 0:
            w = weights[col_idx]
            rows.append({
                "word": idx_to_word[col_idx],
                "value": float(val),
                "weight": float(w),
                "contribution": float(val * w),
            })
    df = pd.DataFrame(rows, columns=["word", "value", "weight", "contribution"])
    return df.sort_values(by="contribution", ascending=False).reset_index(drop=True)

# ------------------------------------------------------------------------
# Task 5.4 — Choosing an operating point
# ------------------------------------------------------------------------
def precision_recall_table(model, X, y, thresholds):
    """Precision, recall, F1 and the number of flagged items at each decision threshold."""
    probas = model.predict_proba(X)[:, 1]
    y_arr = np.asarray(y)
    rows = []
    for th in thresholds:
        y_pred = (probas >= th).astype(int)
        n_flagged = int(y_pred.sum())
        prec = float(precision_score(y_arr, y_pred, pos_label=1, zero_division=0))
        rec = float(recall_score(y_arr, y_pred, pos_label=1, zero_division=0))
        f1 = float(f1_score(y_arr, y_pred, pos_label=1, zero_division=0))
        rows.append({
            "threshold": float(th),
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "n_flagged": n_flagged,
        })
    return pd.DataFrame(rows, columns=["threshold", "precision", "recall", "f1", "n_flagged"])
