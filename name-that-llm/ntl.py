"""Name That LLM — BZ LLM Text Forensics (Kaggle code competition).

Which of 18 LLMs wrote a 40-250 word passage? Prose, not code. Pipeline:

1. Data: competition train + optional external datasets attached as Kaggle inputs,
   with an audit (label mapping to the 18 names, length filter, duplicates) and a
   prompt-leak guard: external passages that are close in content to a competition
   prompt get that prompt's group, so they never train a fold that validates it.
2. Components (each a classifier giving 18 log-scores), the ablation set:
     word_lr     word 1-2 TF-IDF -> LR                 (lexical only)
     char_lr     case-sensitive char 1-5 TF-IDF -> LR  (character only)
     tfidf_lr    word + char -> LR                     (v1 baseline part)
     char_svm    char 3-6 TF-IDF -> linear SVM
     char_nb     char 2-5 counts -> Complement NB      (v1 baseline part)
     char_lm     per-model order-5 char LMs, PPM-style bits/char (v1 baseline part)
     stylo_gbm   ~110 stylometric features -> gradient boosting (stylometry only)
     tfidf_stylo word + char + scaled stylometry -> LR (TF-IDF + stylometry)
     punct_lr    text skeleton (words masked, punctuation/structure kept) -> LR
     hier        family classifier (6) x within-family classifier -> 18
   With external data, components marked EXT train on competition + external rows
   (tfidf_lr stays competition-only, tfidf_lr_ext is its twin: the ext ablation).
3. Prompt-disjoint CV on fixed folds (StratifiedGroupKFold by prompt_id, seed 42),
   out-of-fold scores for every component; per-component balanced accuracy, family
   accuracy and within-family accuracy; temperatures tuned per component.
4. Ensembles on the same OOF: the v1 baseline blend and a greedy ensemble selection
   (Caruana) maximising balanced accuracy. The better one is used.
5. Diagnostics: per-class recall, family confusion, and a topic-held-out CV (prompts
   clustered by vocabulary) to measure how much each view relies on topic.
6. Refit on everything, predict test, validate and write submission.parquet.

Usage: python ntl.py [--data DIR] [--ext DIR ...] [--out DIR] [--folds 5] [--no-domain-cv] [--quick]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack
from scipy.special import log_softmax
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SEED = 42
CV_BUDGET_SEC = float(os.environ.get("CV_BUDGET_SEC", 4.5 * 3600))  # stop adding CV work after this
EXT_CAP = int(os.environ.get("EXT_CAP", "800"))  # max external rows per class (keeps CV within ~2 h)
N_JOBS = int(os.environ.get("N_JOBS", str(min(4, os.cpu_count() or 1))))  # folds trained in parallel
LINK_SIM = float(os.environ.get("LINK_SIM", "0.30"))  # content similarity that ties an ext row to a prompt
T0 = time.time()

FAMILY_PREFIX = [("gpt", "openai"), ("gemini", "google"), ("claude", "anthropic"), ("qwen", "qwen"),
                 ("glm", "zai"), ("kimi", "moonshot")]
BASELINE = ("tfidf_lr", "char_nb", "char_lm")


def log(*a):
  print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def family(label: str) -> str:
  for p, f in FAMILY_PREFIX:
    if label.lower().startswith(p):
      return f
  return re.split(r"[-\d]", label, maxsplit=1)[0] or label


def norm_key(s) -> str:
  s = str(s).strip().lower().split("/")[-1].split(":")[0]
  return re.sub(r"[^a-z0-9]", "", s)


# ------------------------------------------------------------------------------ data
def find_data(arg):
  cands = [arg] if arg else []
  cands += ["/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm"]
  cands += sorted(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/test.csv", recursive=True))
  for d in cands:
    if d and os.path.exists(os.path.join(d, "train.csv")) and os.path.exists(os.path.join(d, "test.csv")):
      return d
  sys.exit(f"train.csv/test.csv not found in {cands}")


def text_hash(t: str) -> str:
  return hashlib.md5(re.sub(r"\s+", " ", t.strip().lower()).encode()).hexdigest()


def read_any(path):
  ext = path.lower().rsplit(".", 1)[-1]
  if ext == "csv":
    return pd.read_csv(path)
  if ext == "parquet":
    return pd.read_parquet(path)
  if ext in ("jsonl", "json"):
    return pd.read_json(path, lines=ext == "jsonl")
  return None


def is_text(col) -> bool:
  return col.dtype == object or pd.api.types.is_string_dtype(col)


def load_external(roots, comp_dir, classes, train_hashes):
  """Finds labelled passage tables under roots, maps labels, filters, audits."""
  canon = {norm_key(c): c for c in classes}
  frames, seen, files = [], set(train_hashes), []
  for r in roots:
    for ext in ("csv", "parquet", "jsonl", "json"):
      files += glob.glob(os.path.join(r, "**", f"*.{ext}"), recursive=True)
  comp_real = os.path.realpath(comp_dir)
  for f in sorted(set(files)):
    base = os.path.basename(f).lower()
    if (os.path.realpath(f).startswith(comp_real) or os.path.getsize(f) > 2e9
        or base.startswith(("submission", "sample_submission", "oof"))):
      continue
    try:
      df = read_any(f)
    except Exception as e:  # noqa: BLE001
      log(f"ext skip {f}: {type(e).__name__}")
      continue
    if df is None or len(df) == 0:
      continue
    # label column: the one whose values map best to the 18 names
    best_lab, best_rate = None, 0.0
    for c in df.columns:
      if is_text(df[c]) and df[c].nunique() <= 200:
        rate = df[c].astype(str).map(lambda v: norm_key(v) in canon).mean()
        if rate > best_rate:
          best_lab, best_rate = c, rate
    strs = [c for c in df.columns if is_text(df[c]) and c != best_lab]
    if best_lab is None or best_rate < 0.3 or not strs:
      continue
    preferred = [c for c in strs if c.lower() in ("text", "passage", "response", "completion", "output",
                                                    "content", "answer", "generation")]
    text_col = preferred[0] if preferred else max(strs, key=lambda c: df[c].astype(str).str.len().mean())
    dd = pd.DataFrame({"text": df[text_col].astype(str),
                       "model": df[best_lab].astype(str).map(lambda v: canon.get(norm_key(v)))})
    n0 = len(dd)
    unmapped = Counter(df.loc[dd["model"].isna().to_numpy(), best_lab].astype(str)).most_common(5)
    dd = dd.dropna(subset=["model"])
    nw = dd["text"].str.split().str.len()
    dd = dd[(nw >= 30) & (nw <= 300)]
    h = dd["text"].map(text_hash)
    dup = (h.isin(seen) | h.duplicated()).to_numpy()
    seen.update(h[~dup])
    dd = dd[~dup].copy()
    dd["source"] = f
    log(f"ext {f}: {n0} rows, text={text_col!r} label={best_lab!r} ({best_rate:.0%} mapped), "
        f"kept {len(dd)} after length+dedup ({int(dup.sum())} duplicates); unmapped {unmapped}")
    frames.append(dd)
  if not frames:
    return pd.DataFrame(columns=["text", "model", "source"])
  ext = pd.concat(frames, ignore_index=True)
  ext = ext.sample(frac=1, random_state=SEED).groupby("model").head(EXT_CAP).reset_index(drop=True)
  return ext


def link_prompts(train, ext):
  """Gives each external row the prompt_id of its nearest competition passage if close in content."""
  vec = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True)
  A = vec.fit_transform(train["text"])
  B = vec.transform(ext["text"])
  pid = train["prompt_id"].to_numpy()
  groups = np.empty(len(ext), dtype=object)
  best = np.zeros(len(ext))
  for s in range(0, len(ext), 2000):
    sim = (B[s:s + 2000] @ A.T).toarray()
    j, m = sim.argmax(1), sim.max(1)
    best[s:s + len(m)] = m
    for i in range(len(j)):
      groups[s + i] = pid[j[i]] if m[i] >= LINK_SIM else f"ext{s + i}"
  q = np.quantile(best, [0.1, 0.5, 0.9, 0.99])
  log(f"ext->train content similarity quantiles 10/50/90/99%: {np.round(q, 3).tolist()} (link at {LINK_SIM})")
  return groups


# ------------------------------------------------------------------------ stylometry
PUNCT = [",", ";", ":", ".", "—", "–", " - ", "-", "(", ")", "[", "]", "\"", "“", "”", "'", "’", "‘", "…",
         "...", "!", "?", "*", "**", "#", "`", "_", "/", "&", "%", "$", "\n", "\n\n", "e.g.", "i.e.", "etc."]
FUNC = ("and but or so yet because although though while whereas which that who whom whose this these those "
        "it its they them their we our us you your i me my he she his her not no also however moreover "
        "therefore thus hence indeed instead rather often perhaps may might can could would should must "
        "will shall very more most less such both each every all some any one first finally ultimately "
        "essentially simply truly really just only even still").split()
FUNC_IDX = {w: i for i, w in enumerate(FUNC)}
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def stylo(t: str) -> list:
  """~120 features: punctuation, sentence rhythm, quotes, markdown, vocabulary, syntax words."""
  nc = max(len(t), 1)
  words = WORD_RE.findall(t)
  nw = max(len(words), 1)
  lw = [w.lower() for w in words]
  sents = [s for s in SENT_RE.split(t.strip()) if s.strip()]
  sl = np.array([len(WORD_RE.findall(s)) for s in sents] or [0], float)
  diffs = np.abs(np.diff(sl)) if len(sl) > 1 else np.array([0.0])
  paras = [p for p in re.split(r"\n\s*\n", t) if p.strip()]
  cnt = Counter(lw)
  f = [len(t), nw, len(sents), sl.mean(), sl.std(), sl.max(), sl.min(), np.median(sl),
       (sl < 8).mean(), (sl > 30).mean(), diffs.mean() / (sl.mean() + 1e-9), len(paras),
       np.mean([len(w) for w in words]) if words else 0, len(cnt) / nw,
       sum(1 for v in cnt.values() if v == 1) / nw,
       sum(c.isupper() for c in t) / nc, sum(c.isdigit() for c in t) / nc,
       sum(ord(c) > 127 for c in t) / nc, sum(1 for w in lw if "'" in w) / nw,
       len(re.findall(r"(?m)^\s*[-*•]\s", t)), len(re.findall(r"(?m)^\s*\d+[.)]\s", t)),
       len(re.findall(r"(?m)^#+\s", t)), t.count("**") / 2,
       float(t.rstrip().endswith("?")), float(t.lstrip()[:1] in "\"“'‘*#-"),
       sum(1 for s in sents if s.rstrip().endswith("?")) / max(len(sents), 1),
       len(re.findall(r"\b[A-Z][a-z]+\b", t)) / nw]
  f += [t.count(p) * 1000 / nc for p in PUNCT]
  fw = np.zeros(len(FUNC))
  for w in lw:
    if w in FUNC_IDX:
      fw[FUNC_IDX[w]] += 1
  f += list(fw * 100 / nw)
  first = lw[0] if lw else ""
  f += [float(first == w) for w in ("the", "in", "a", "this", "while", "at", "when", "it")]
  return f


def stylo_matrix(texts):
  return np.array([stylo(t) for t in texts], dtype=np.float32)


def skeleton(t: str) -> str:
  """Masks words and digits, keeps punctuation, spacing and structure."""
  t = re.sub(r"\d+", "9", t)
  t = re.sub(r"\b[A-Z][A-Za-z']*\b", "W", t)
  return re.sub(r"\b[a-z][a-z']*\b", "w", t)


# ------------------------------------------------------------------------ components
def wvec():
  return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True,
                         token_pattern=r"(?u)\b\w+\b|[^\w\s]", max_features=300_000)


def cvec(lo=1, hi=5, mf=400_000):
  return TfidfVectorizer(analyzer="char", ngram_range=(lo, hi), min_df=3, sublinear_tf=True,
                         lowercase=False, max_features=mf)


def lr(C=20):
  return LogisticRegression(C=C, max_iter=3000, class_weight="balanced")


class Linear:
  """Vectorizers (+ optional stylometry) -> one linear classifier."""

  def __init__(self, vecs, clf, transform=None, dense=False):
    self.vecs, self.clf, self.tr, self.dense = vecs, clf, transform, dense

  def X(self, texts, fit=False):
    src = [self.tr(t) for t in texts] if self.tr else texts
    mats = [v.fit_transform(src) if fit else v.transform(src) for v in self.vecs]
    if self.dense:
      s = stylo_matrix(texts)
      s = self.scaler.fit_transform(s) if fit else self.scaler.transform(s)
      mats.append(csr_matrix(np.clip(np.nan_to_num(s), -5, 5) * 0.3))
    return hstack(mats).tocsr() if len(mats) > 1 else mats[0]

  def fit(self, texts, y, k):
    self.scaler = StandardScaler()
    self.clf.fit(self.X(texts, True), y)
    self.cls = self.clf.classes_
    self.k = k
    return self

  def logp(self, texts):
    X = self.X(texts)
    if isinstance(self.clf, ComplementNB):
      z = log_softmax(self.clf.predict_joint_log_proba(X), axis=1)
    elif hasattr(self.clf, "predict_log_proba"):
      z = self.clf.predict_log_proba(X)
    else:
      z = self.clf.decision_function(X)
    return expand(z, self.cls, self.k)


def expand(z, cls, k, fill=-30.0):
  """Maps columns of a classifier trained on a subset of classes to all k."""
  if len(cls) == k:
    return z
  out = np.full((z.shape[0], k), fill)
  out[:, cls] = z
  return out


class StyloGBM:
  def fit(self, texts, y, k):
    self.k = k
    self.m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=15,
                                            l2_regularization=1.0, class_weight="balanced",
                                            random_state=SEED)
    self.m.fit(stylo_matrix(texts), y)
    return self

  def logp(self, texts):
    return expand(np.log(np.clip(self.m.predict_proba(stylo_matrix(texts)), 1e-9, 1)), self.m.classes_, self.k)


class Hier:
  """log P(model) = log P(family) + log P(model | family)."""

  def __init__(self, fam_of):
    self.fam_of = fam_of  # class index -> family index

  def fit(self, texts, y, k):
    self.k = k
    self.vw, self.vc = wvec(), cvec()
    X = hstack([self.vw.fit_transform(texts), self.vc.fit_transform(texts)]).tocsr()
    fy = self.fam_of[y]
    self.fam = lr(10).fit(X, fy)
    self.sub = {}
    for f in np.unique(fy):
      idx = np.where(fy == f)[0]
      if len(np.unique(y[idx])) > 1:
        self.sub[f] = lr(30).fit(X[idx], y[idx])
    return self

  def logp(self, texts):
    X = hstack([self.vw.transform(texts), self.vc.transform(texts)]).tocsr()
    fl = self.fam.predict_log_proba(X)
    fam_col = {f: j for j, f in enumerate(self.fam.classes_)}
    out = np.full((len(texts), self.k), -30.0)
    for c in range(self.k):
      if self.fam_of[c] in fam_col:
        out[:, c] = fl[:, fam_col[self.fam_of[c]]]
    for m in self.sub.values():
      sl = m.predict_log_proba(X)
      for j, c in enumerate(m.classes_):
        out[:, c] += sl[:, j]
    return out


class CharLM:
  """Per-class order-N character LMs with Witten-Bell interpolation (PPM-like).

  logp = -bits per char per class: the cost of compressing the passage with each
  class's statistics.
  """

  def __init__(self, order=5):
    self.n = order

  def fit(self, texts, y, k):
    self.k, n = k, self.n
    pair = defaultdict(lambda: np.zeros(k, np.float32))
    ctx = defaultdict(lambda: np.zeros(k, np.float32))
    types = defaultdict(lambda: np.zeros(k, np.float32))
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
      for o in range(n + 1):
        h = s[i - o:i]
        c = ctx.get(h)
        if c is None:
          break
        tt = types[h]
        p = np.where(c > 0, (pair.get(h + ch, z) + tt * p) / np.maximum(c + tt, 1e-9), p)
      total += np.log2(np.maximum(p, 1e-12))
    return total / max(len(t), 1)

  def logp(self, texts):
    return np.vstack([self.score(t) for t in texts])


def components(fam_of, has_ext, quick=False):
  """name -> (factory, trains on external data too)."""
  E = has_ext
  c = {
      "tfidf_lr": (lambda: Linear([wvec(), cvec()], lr()), False),
      "char_nb": (lambda: Linear([CountVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2,
                                                  lowercase=False, max_features=600_000)],
                                 ComplementNB(alpha=0.3)), False),
      "char_lm": (lambda: CharLM(), False),
      "word_lr": (lambda: Linear([wvec()], lr()), E),
      "char_lr": (lambda: Linear([cvec()], lr()), E),
      "char_svm": (lambda: Linear([cvec(3, 6, 600_000)], LinearSVC(C=0.5, class_weight="balanced")), E),
      "stylo_gbm": (lambda: StyloGBM(), E),
      "tfidf_stylo": (lambda: Linear([wvec(), cvec()], lr(), dense=True), E),
      "punct_lr": (lambda: Linear([cvec(1, 6, 300_000)], lr(5), transform=skeleton), E),
      "hier": (lambda: Hier(fam_of), E),
  }
  if E:
    c["tfidf_lr_ext"] = (lambda: Linear([wvec(), cvec()], lr()), True)
  if quick:
    c = {k: v for k, v in c.items() if k in ("tfidf_lr", "stylo_gbm", "punct_lr", "hier", "tfidf_lr_ext")}
  return c


# ------------------------------------------------------------------------- metrics
def bal_acc(y, p):
  return balanced_accuracy_score(y, p.argmax(1))


def balanced_ll(z, y):
  lp = log_softmax(z, axis=1)[np.arange(len(y)), y]
  return float(np.mean([lp[y == c].mean() for c in np.unique(y)]))


def tune_temp(z, y):
  return max((balanced_ll(z * t, y), t) for t in (0.1, 0.3, 1, 3, 10, 30, 100, 300))[1]


def family_scores(y, p, fam_of):
  pred = p.argmax(1)
  ok = fam_of[pred] == fam_of[y]
  return ok.mean(), (pred == y)[ok].mean() if ok.any() else 0.0


def ensemble_select(parts, y, iters=40):
  """Greedy ensemble selection with replacement (Caruana et al. 2004) on balanced accuracy."""
  chosen, cur, best_score, best_chosen = [], None, -1.0, []
  for _ in range(iters):
    cand = []
    for n, p in parts.items():
      z = p if cur is None else (cur * len(chosen) + p) / (len(chosen) + 1)
      cand.append((bal_acc(y, z) + 1e-4 * balanced_ll(z, y), n, z))
    s, n, cur = max(cand, key=lambda x: x[0])
    chosen.append(n)
    if s > best_score + 1e-9:
      best_score, best_chosen = s, list(chosen)
  w = Counter(best_chosen)
  return {n: w[n] / len(best_chosen) for n in w}


def combine(parts, weights):
  return sum(weights[n] * parts[n] for n in weights)


def validate_submission(sub, test, classes, d):
  assert list(sub.columns) == ["id", "model"], list(sub.columns)
  assert len(sub) == len(test) and (sub["id"].to_numpy() == test["id"].to_numpy()).all(), "ids / order"
  assert sub["model"].notna().all() and sub["id"].notna().all(), "nulls"
  bad = set(sub["model"]) - set(classes)
  assert not bad, f"unknown labels {bad}"
  if len(classes) != 18:
    log(f"WARNING: train has {len(classes)} classes, expected 18")
  for name in ("sample_submission.parquet", "sample_submission.csv"):
    p = os.path.join(d, name)
    if os.path.exists(p):
      ss = read_any(p)
      assert list(ss.columns) == list(sub.columns), f"columns differ from {name}: {list(ss.columns)}"
  log("submission validated: columns, ids and order, no nulls, labels within the 18 classes")


# ---------------------------------------------------------------------------- main
def run_cv(comps, names, texts, y, groups, k, folds, ext, budget):
  ext_texts, ext_y, ext_groups = ext
  oof = {}
  for name in names:
    if time.time() - T0 > budget:
      log(f"CV time budget reached: {name} skipped (left out of the ensemble)")
      continue
    make, uses_ext = comps[name]

    def fold(tr, va):
      tr_t, tr_y = [texts[i] for i in tr], y[tr]
      if uses_ext and len(ext_texts):
        vprompts = set(groups[va])
        keep = [i for i in range(len(ext_texts)) if ext_groups[i] not in vprompts]
        tr_t = tr_t + [ext_texts[i] for i in keep]
        tr_y = np.concatenate([tr_y, ext_y[keep]])
      return va, make().fit(tr_t, tr_y, k).logp([texts[i] for i in va])

    o = np.zeros((len(texts), k))
    for va, z in Parallel(n_jobs=N_JOBS)(delayed(fold)(tr, va) for tr, va in folds):
      o[va] = z
    oof[name] = o
    log(f"CV {name:12s} bal.acc {bal_acc(y, o):.4f}")
  return oof


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--data")
  ap.add_argument("--ext", nargs="*", default=None, help="folders with external data (default /kaggle/input)")
  ap.add_argument("--out", default=".")
  ap.add_argument("--folds", type=int, default=5)
  ap.add_argument("--no-domain-cv", action="store_true")
  ap.add_argument("--quick", action="store_true")
  a, _ = ap.parse_known_args()  # Jupyter passes its own -f argument

  d = find_data(a.data)
  train, test = pd.read_csv(os.path.join(d, "train.csv")), pd.read_csv(os.path.join(d, "test.csv"))
  train["text"] = train["text"].fillna("").astype(str)
  test["text"] = test["text"].fillna("").astype(str)
  if "prompt_id" not in train:
    train["prompt_id"] = np.arange(len(train))
  log(f"data {d}: train {train.shape}, test {test.shape}")
  classes = sorted(train["model"].unique())
  k = len(classes)
  cidx = {c: i for i, c in enumerate(classes)}
  fams = sorted({family(c) for c in classes})
  fam_of = np.array([fams.index(family(c)) for c in classes])
  log(f"{k} classes, {len(fams)} families: " + ", ".join(
      f"{f}({sum(family(c) == f for c in classes)})" for f in fams))
  y = train["model"].map(cidx).to_numpy()
  texts = train["text"].tolist()
  groups = train["prompt_id"].to_numpy()

  # ---- external data: audit + prompt-leak guard
  roots = a.ext if a.ext is not None else (["/kaggle/input"] if os.path.isdir("/kaggle/input") else [])
  ext = load_external(roots, d, classes, set(train["text"].map(text_hash))) if roots else pd.DataFrame()
  if len(ext):
    ext_groups = link_prompts(train, ext)
    linked = sum(not str(g).startswith("ext") for g in ext_groups)
    log(f"external: {len(ext)} rows kept; {linked} linked to a competition prompt (held out with its fold)")
    log("external rows per class:\n" + ext["model"].value_counts().reindex(classes).fillna(0).astype(int)
        .to_string())
    nw = ext["text"].str.split().str.len()
    log(f"external words per passage: median {nw.median():.0f} (train "
        f"{train['text'].str.split().str.len().median():.0f})")
    missing = [c for c in classes if c not in set(ext["model"])]
    if missing:
      log(f"external data has no rows for {missing}")
    ext_data = (ext["text"].tolist(), ext["model"].map(cidx).to_numpy(), ext_groups)
  else:
    ext_data = ([], np.array([], int), np.array([]))
    log("external: none found (attach datasets with Add Input to use them)")

  comps = components(fam_of, len(ext) > 0, a.quick)
  weights = {n: 1 / 3 for n in BASELINE if n in comps} or {n: 1 / len(comps) for n in comps}
  temps = {n: 1.0 for n in comps}

  if a.folds > 1:
    folds = list(StratifiedGroupKFold(a.folds, shuffle=True, random_state=SEED).split(texts, y, groups))
    oof = run_cv(comps, list(comps), texts, y, groups, k, folds, ext_data, CV_BUDGET_SEC)
    temps.update({n: tune_temp(o, y) for n, o in oof.items()})
    parts = {n: log_softmax(o * temps[n], axis=1) for n, o in oof.items()}

    log("ablation, prompt-disjoint CV on identical folds (family = right lab, in-fam = right model given lab):")
    print(f"{'component':14s} {'bal.acc':>8s} {'family':>8s} {'in-fam':>8s}  temp")
    for n, p in parts.items():
      fa, wa = family_scores(y, p, fam_of)
      print(f"{n:14s} {bal_acc(y, p):8.4f} {fa:8.4f} {wa:8.4f}  {temps[n]}")
    scores = {}
    base = {n: 1 / 3 for n in BASELINE if n in parts}
    if len(base) == 3:
      scores["baseline_v1"] = (bal_acc(y, combine(parts, base)), base)
    sel = ensemble_select(parts, y)
    scores["ensemble"] = (bal_acc(y, combine(parts, sel)), sel)
    for n, (s, w) in scores.items():
      print(f"{n:14s} {s:8.4f}  " + ", ".join(f"{m}:{v:.2f}" for m, v in w.items()))
    best = max(scores, key=lambda n: scores[n][0])
    weights = scores[best][1]
    log(f"using {best}: CV balanced accuracy {scores[best][0]:.4f}")

    final = combine(parts, weights)
    pred = final.argmax(1)
    rec = pd.Series({c: (pred[y == i] == i).mean() for i, c in enumerate(classes)})
    log("per-class recall:\n" + rec.sort_values().round(3).to_string())
    cm = pd.crosstab(pd.Series([fams[f] for f in fam_of[y]], name="true"),
                     pd.Series([fams[f] for f in fam_of[pred]], name="pred"))
    log("family confusion:\n" + cm.to_string())
    pd.DataFrame(final, columns=classes).assign(id=train["id"].to_numpy(), model=train["model"]).to_parquet(
        os.path.join(a.out, "oof.parquet"), index=False)

    # ---- topic generalisation: prompts clustered by vocabulary, whole clusters held out
    if not a.no_domain_cv and time.time() - T0 < CV_BUDGET_SEC:
      ptext = train.groupby("prompt_id")["text"].apply(" ".join)
      nclu = min(5, len(ptext))
      Xp = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True).fit_transform(ptext)
      clu = dict(zip(ptext.index, KMeans(nclu, n_init=10, random_state=SEED).fit_predict(Xp)))
      topic = train["prompt_id"].map(clu).to_numpy()
      log(f"topic clusters (prompts per cluster): {dict(Counter(clu.values()))}")
      tfolds = list(GroupKFold(nclu).split(texts, y, topic))
      probe = [n for n in ("word_lr", "char_lr", "stylo_gbm", "punct_lr", "tfidf_lr") if n in comps]
      no_ext = ([], np.array([], int), np.array([]))
      toof = run_cv({n: (comps[n][0], False) for n in probe}, probe, texts, y, groups, k, tfolds, no_ext,
                    CV_BUDGET_SEC + 1800)
      log("topic-held-out CV (competition data only); a big drop vs prompt-CV = topic reliance:")
      for n, o in toof.items():
        ref = f"{bal_acc(y, oof[n]):.4f}" if n in oof and not comps[n][1] else "  (ext)"
        print(f"{n:14s} topic-CV {bal_acc(y, o):.4f}   prompt-CV {ref}")

  # ---- refit on everything and predict
  ext_texts, ext_y, _ = ext_data
  ttexts = test["text"].tolist()
  parts = {}
  for n in weights:
    make, uses_ext = comps[n]
    tr_t = texts + ext_texts if uses_ext else texts
    tr_y = np.concatenate([y, ext_y]) if uses_ext and len(ext_texts) else y
    parts[n] = log_softmax(make().fit(tr_t, tr_y, k).logp(ttexts) * temps[n], axis=1)
    log(f"refit + predict {n}")
  pred = np.array(classes)[combine(parts, weights).argmax(1)]
  sub = pd.DataFrame({"id": test["id"].to_numpy(), "model": pred})
  validate_submission(sub, test, classes, d)
  sub.to_parquet(os.path.join(a.out, "submission.parquet"), index=False)
  log(f"wrote submission.parquet {sub.shape}; predicted mix:\n{sub['model'].value_counts().to_string()}")


if __name__ == "__main__":
  main()
