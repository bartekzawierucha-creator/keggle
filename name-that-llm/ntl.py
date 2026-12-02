"""Name That LLM — BZ solution (Kaggle code competition).

Which of 18 LLMs wrote a passage? Three complementary views of style, blended:

  A. TF-IDF (word 1-2 grams + case-sensitive char 1-5 grams) -> logistic regression
  B. char 2-5 gram counts -> Complement Naive Bayes
  C. per-model character language models (order-N Witten-Bell / PPM-style
     interpolation): the cost, in bits per char, of encoding the passage with
     each model's "compressor". The lowest cost = most likely author.

Every run does its own prompt-disjoint cross-validation on train (GroupKFold by
prompt_id, like the hidden test whose prompts are unseen), picks the blend weights
and the temperatures on the out-of-fold predictions, prints the CV balanced
accuracy, then refits on all of train and writes submission.parquet (id, model).

Runs offline on Kaggle CPU. Usage:
  python ntl.py                         # Kaggle: finds the competition data itself
  python ntl.py --data DIR --out DIR    # local
  python ntl.py --folds 0               # skip CV, use default weights (fast)
"""

from __future__ import annotations

import argparse
import glob
import itertools
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.special import log_softmax, softmax
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import ComplementNB
from scipy.sparse import hstack

LM_ORDER = 5  # context length of the character language model
T0 = time.time()


def log(*a):
  print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ----------------------------------------------------------------------------- data
def find_data(arg: str | None) -> str:
  cands = [arg] if arg else []
  cands += ["/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm"]
  cands += sorted(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/train.csv", recursive=True))
  for d in cands:
    if d and os.path.exists(os.path.join(d, "train.csv")):
      return d
  sys.exit(f"train.csv not found in {cands}")


# ----------------------------------------------------------------------- model A, B
class Tfidf:
  name = "tfidf_lr"

  def fit(self, texts, y, k):
    self.word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                lowercase=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
    self.char = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=3, sublinear_tf=True,
                                lowercase=False, max_features=400_000)
    X = hstack([self.word.fit_transform(texts), self.char.fit_transform(texts)]).tocsr()
    self.clf = LogisticRegression(C=20, max_iter=3000, class_weight="balanced")
    self.clf.fit(X, y)
    return self

  def logp(self, texts):
    X = hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()
    return self.clf.predict_log_proba(X)


class CharNB:
  name = "char_nb"

  def fit(self, texts, y, k):
    self.vec = CountVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, lowercase=False,
                               max_features=600_000)
    self.clf = ComplementNB(alpha=0.3).fit(self.vec.fit_transform(texts), y)
    return self

  def logp(self, texts):
    # ComplementNB scores are not calibrated; the blend learns a temperature
    return log_softmax(self.clf.predict_joint_log_proba(self.vec.transform(texts)), axis=1)


# ------------------------------------------------------------------------- model C
class CharLM:
  """Per-class order-N character LMs with Witten-Bell interpolation (PPM-like).

  Counts are stored per n-gram as a vector over classes, so one pass over a passage
  scores it under all classes at once. logp returns -bits per char per class.
  """

  name = "char_lm"

  def __init__(self, order: int = LM_ORDER):
    self.n = order

  def fit(self, texts, y, k):
    self.k = k
    n = self.n
    pair = defaultdict(lambda: np.zeros(k, np.float32))  # context+char -> counts
    ctx = defaultdict(lambda: np.zeros(k, np.float32))  # context -> total
    types = defaultdict(lambda: np.zeros(k, np.float32))  # context -> distinct followers
    vocab = set()
    for t, c in zip(texts, y):
      s = "\x02" * n + t
      vocab.update(t)
      for i in range(n, len(s)):
        ch = s[i]
        for o in range(n + 1):
          h = s[i - o:i]
          v = pair[h + ch]
          if v[c] == 0:
            types[h][c] += 1
          v[c] += 1
          ctx[h][c] += 1
    self.pair, self.ctx, self.types = dict(pair), dict(ctx), dict(types)
    self.uniform = 1.0 / (len(vocab) + 1)
    self.zero = np.zeros(k, np.float32)
    return self

  def score(self, t):
    n, pair, ctx, types, z = self.n, self.pair, self.ctx, self.types, self.zero
    s = "\x02" * n + t
    total = np.zeros(self.k)
    for i in range(n, len(s)):
      ch = s[i]
      p = np.full(self.k, self.uniform)
      for o in range(n + 1):  # from the empty context up to order n
        h = s[i - o:i]
        c = ctx.get(h)
        if c is None:
          break
        tt = types[h]
        # a class that never saw this context keeps its lower-order estimate
        p = np.where(c > 0, (pair.get(h + ch, z) + tt * p) / np.maximum(c + tt, 1e-9), p)
      total += np.log2(np.maximum(p, 1e-12))
    return total / max(len(t), 1)

  def logp(self, texts):
    return np.vstack([self.score(t) for t in texts])  # higher = cheaper to encode


MODELS = [Tfidf, CharNB, CharLM]


# ------------------------------------------------------------------------ blending
def blend(parts, weights, temps):
  return sum(w * log_softmax(p * t, axis=1) for p, w, t in zip(parts, weights, temps))


def tune(oof, y):
  """Grid-searches a temperature per model, then blend weights, on OOF scores."""
  temps = []
  for p in oof:
    best = max((balanced_ll(p * t, y), t) for t in (0.3, 1, 3, 10, 30, 100, 300))
    temps.append(best[1])
  grid = [w for w in itertools.product(*[np.arange(0, 1.01, 0.1)] * len(oof)) if abs(sum(w) - 1) < 1e-6]
  scored = [(balanced_accuracy_score(y, blend(oof, w, temps).argmax(1)), w) for w in grid]
  acc, w = max(scored)
  return [round(float(x), 2) for x in w], temps, acc


def balanced_ll(z, y):
  """Class-balanced mean log-likelihood (for picking temperatures)."""
  lp = log_softmax(z, axis=1)[np.arange(len(y)), y]
  return np.mean([lp[y == c].mean() for c in np.unique(y)])


# ---------------------------------------------------------------------------- main
def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--data")
  ap.add_argument("--out", default=".")
  ap.add_argument("--folds", type=int, default=5)
  a, _ = ap.parse_known_args()  # Jupyter passes its own -f argument

  d = find_data(a.data)
  train, test = pd.read_csv(os.path.join(d, "train.csv")), pd.read_csv(os.path.join(d, "test.csv"))
  log(f"data {d}: train {train.shape}, test {test.shape}")
  classes = sorted(train["model"].unique())
  k = len(classes)
  y = train["model"].map({c: i for i, c in enumerate(classes)}).to_numpy()
  texts = train["text"].fillna("").astype(str).tolist()
  groups = train["prompt_id"] if "prompt_id" in train else np.arange(len(train))

  weights, temps = [0.4, 0.2, 0.4], [3.0, 1.0, 30.0]
  if a.folds > 1:
    oof = [np.zeros((len(train), k)) for _ in MODELS]
    for f, (tr, va) in enumerate(GroupKFold(a.folds).split(texts, y, groups)):
      for j, M in enumerate(MODELS):
        m = M().fit([texts[i] for i in tr], y[tr], k)
        oof[j][va] = m.logp([texts[i] for i in va])
        log(f"fold {f} {M.name}: bal.acc {balanced_accuracy_score(y[va], oof[j][va].argmax(1)):.4f}")
    for j, M in enumerate(MODELS):
      log(f"CV {M.name}: {balanced_accuracy_score(y, oof[j].argmax(1)):.4f}")
    weights, temps, acc = tune(oof, y)
    log(f"CV blend: {acc:.4f}  weights {weights}  temps {temps}")
    pd.DataFrame(blend(oof, weights, temps), columns=classes).assign(id=train["id"]).to_parquet(
        os.path.join(a.out, "oof.parquet"), index=False)

  ttexts = test["text"].fillna("").astype(str).tolist()
  parts = []
  for M in MODELS:
    parts.append(M().fit(texts, y, k).logp(ttexts))
    log(f"full fit + predict {M.name}")
  pred = np.array(classes)[blend(parts, weights, temps).argmax(1)]
  sub = pd.DataFrame({"id": test["id"], "model": pred})
  sub.to_parquet(os.path.join(a.out, "submission.parquet"), index=False)
  log(f"wrote submission.parquet {sub.shape}; predicted mix:\n{sub['model'].value_counts().to_string()}")


if __name__ == "__main__":
  main()
