# Name That LLM — BZ

Kaggle: <https://www.kaggle.com/competitions/name-that-llm> · metric: balanced accuracy (18 classes).

Three views of writing style, blended:

| Model | Idea |
|---|---|
| `tfidf_lr` | word 1–2 + case-sensitive char 1–5 TF-IDF → logistic regression |
| `char_nb` | char 2–5 counts → Complement Naive Bayes |
| `char_lm` | one order-5 character LM per model (Witten-Bell, PPM-style): bits/char to *compress* the passage with each model's statistics |

Each run does a 5-fold **prompt-disjoint** CV on train (the hidden test has unseen
prompts), tunes temperatures and blend weights on out-of-fold predictions, prints the
CV score, refits on all data and writes `submission.parquet` (`id`, `model`).

## Submit (Kaggle website)
1. Competition page → **Code → New Notebook** (data is attached automatically).
2. **File → Import Notebook** → upload `name-that-llm-bz.ipynb` (or paste `ntl.py` into one cell).
3. Settings: **Accelerator: None**, **Internet: Off**.
4. **Save Version → Save & Run All**. The log shows `CV blend: …`.
5. Open the saved version → **Submit to Competition**.

## Local
```bash
pip install numpy pandas pyarrow scikit-learn scipy
python tests/synthetic.py /tmp/syn && python ntl.py --data /tmp/syn --out /tmp/syn --folds 4
python ntl.py --data <dir with train.csv/test.csv>
```
