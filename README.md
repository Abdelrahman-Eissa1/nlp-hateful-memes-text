# Hateful meme detection from text: classical NLP from scratch

Course project for **Natural Language Processing (344.175)** at **JKU Linz**, winter semester 2026/27, done in a team of two.
The task: decide from a meme's text alone whether the meme is hateful, using the
[Hateful Memes](https://ai.meta.com/tools/hatefulmemes/) dataset (Kiela et al., NeurIPS 2020).
Each pipeline was built step by step in NumPy, with scikit-learn only for the final classifiers.

> **Content note:** the dataset contains offensive content. It is not included here, and this repository contains no examples from it.

## What we built

**Assignment 1: preprocessing and bag of words** ([`src/a1_preprocessing_bag_of_words.py`](src/a1_preprocessing_bag_of_words.py))
- Data analysis: label balance and majority baseline, words associated with each class, and texts that occur with both labels (about one in five training memes has a twin with the same text and the opposite label).
- Preprocessing: normalization (URLs, numbers, punctuation), tokenization, stop words, Porter stemming and WordNet lemmatization. We compared the vocabulary sizes of four pipelines.
- Dictionary with `min_count` and an OOV token; tf, df and idf by hand; a sparse tf-idf document-word matrix; BM25 weighting.
- Logistic regression with model selection on the dev set, top-weighted words, per-prediction explanations and a precision/recall table across decision thresholds.

**Assignment 2: word vectors, a neural network and language models** ([`src/a2_word_vectors_nn_language_models.py`](src/a2_word_vectors_nn_language_models.py))
- AUROC implemented from scratch.
- Co-occurrence counts and PPMI vectors, cosine similarity and nearest neighbours, and the skip-gram negative-sampling loss with its gradients. Meme vectors are built by averaging word vectors (PPMI, fastText whole-word and subword).
- A one-hidden-layer neural network in NumPy: forward pass, numerically stable binary cross-entropy, backpropagation, SGD and early stopping.
- Unigram and bigram language models with Laplace smoothing, one per class, combined into a classifier.

## Results (test_seen split, 1,000 memes, majority baseline 0.51)

| Model | Test accuracy | Test AUROC |
|---|---|---|
| Bag of words, tf-idf + logistic regression (A1) | 0.568 | 0.636 |
| Logistic regression on PPMI averages | 0.548 | 0.623 |
| Logistic regression on fastText subword averages | 0.552 | 0.622 |
| MLP (NumPy) on fastText subword averages | 0.553 | 0.621 |
| Class unigram language models (Naive Bayes) | 0.583 | 0.623 |
| Class bigram language models | 0.548 | 0.512 |

**What we learned:** on short, deliberately confounded meme texts, learned word vectors and a small neural network did not beat counting words. All models stay close to an AUROC of 0.62–0.64, because many memes are only hateful in combination with their picture. The text cannot tell them apart. The class bigram models were the weakest: they labelled only 7.6% of dev memes as hateful and stayed near chance on AUROC.

## Team

A two-student project at JKU Linz:
- **Abdelrahman Eissa** ([@Abdelrahman-Eissa1](https://github.com/Abdelrahman-Eissa1))
- **Teammate:** a fellow JKU student (name and GitHub link to be added)

## Notes

- `src/` holds our implementations of the graded functions. The course notebooks (instructions, data loading, tests and plots) belong to the course and are not included, so the files are not meant to run on their own.
- Python, NumPy, pandas, SciPy, scikit-learn, NLTK.
