# Name That LLM — BZ LLM Text Forensics

Kaggle: <https://www.kaggle.com/competitions/name-that-llm> · 18 models, 6 labs · metric: balanced accuracy.
Passages are prose (40–250 words); hidden test prompts are unseen, so every validation is **prompt-disjoint**.

## Pipeline (`ntl.py`, also as `name-that-llm-bz.ipynb`)
1. **Data** — competition train + any external labelled passages attached on Kaggle (*Add Input*).
   Audit per file: label mapping to the 18 names, unmapped labels, 30–300 word filter, duplicates
   (vs train and within), per-class counts, length comparison. **Prompt-leak guard:** an external
   passage close in content to a competition prompt inherits its prompt group and is removed from
   any fold that validates that prompt. Cap `EXT_CAP` rows per class.
2. **Components** (ablation set, each → 18 scores):

   | name | view |
   |---|---|
   | `word_lr` | word 1–2 TF-IDF → LR (lexical only) |
   | `char_lr` | case-sensitive char 1–5 TF-IDF → LR (characters only) |
   | `tfidf_lr` / `tfidf_lr_ext` | word + char → LR, without / with external data |
   | `char_svm` | char 3–6 → linear SVM |
   | `char_nb` | char 2–5 counts → Complement NB |
   | `char_lm` | per-model order-5 char LMs, PPM-style bits/char (compression) |
   | `stylo_gbm` | ~120 stylometric features → gradient boosting (stylometry only) |
   | `tfidf_stylo` | TF-IDF + scaled stylometry → LR |
   | `punct_lr` | words masked to `w`/`W`, punctuation + structure kept → LR |
   | `hier` | family (6) × within-family model → 18 |
3. **CV** — fixed `StratifiedGroupKFold(5, seed 42)` by `prompt_id`; out-of-fold scores for every
   component on identical folds; balanced accuracy, family accuracy, within-family accuracy.
4. **Ensemble** — v1 baseline blend vs greedy ensemble selection (Caruana) on balanced accuracy;
   the better one is used. Per-class recall and family confusion are printed.
5. **Topic generalisation** — prompts clustered by vocabulary (KMeans, 5); whole topic clusters held
   out. A large drop vs prompt-CV means the view relies on topic, not style.
6. **Submission** — refit on all data, validate (columns `id, model`, ids and order equal to test, no
   nulls, labels within the 18), write `submission.parquet`.

Stylometry: punctuation rates (, ; : — – ( ) quotes straight/curly …), sentence length mean / sd /
min / max / median, short- and long-sentence share, rhythm (mean |Δ length|), paragraphs, markdown
(lists, numbering, headers, bold), lexical richness (TTR, hapax), function words (conjunctions,
pronouns, subordinators, hedges), contractions, capitals, digits, non-ASCII, opening word.

## Run on Kaggle
1. Competition page → **Code → New Notebook** → **File → Import Notebook** → `name-that-llm-bz.ipynb`.
2. Settings: **Accelerator None**, **Internet Off**. Optional: *Add Input* → external datasets, e.g.
   `willrice/name-that-llm-openrouter-harvest`, `enaimaan/ntl-openai-generated-responses`.
3. **Save Version → Save & Run All** (CV + fit, roughly 0.5–2 h) → **Submit to Competition**.

Env knobs: `EXT_CAP` (800), `LINK_SIM` (0.30), `CV_BUDGET_SEC` (16200), `N_JOBS` (4).

## Local
```bash
pip install numpy pandas pyarrow scikit-learn scipy joblib
python tests/synthetic.py /tmp/syn && python ntl.py --data /tmp/syn/comp --ext /tmp/syn --out /tmp --folds 4
python make_notebook.py   # after editing ntl.py
```
