"""Builds name-that-llm-bz.ipynb (one code cell = ntl.py) for Kaggle import."""
import json

src = open("ntl.py", encoding="utf-8").read()
nb = {"cells": [
    {"cell_type": "markdown", "metadata": {}, "source": [
        "# Name That LLM — BZ LLM Text Forensics\n",
        "Ten views of style (TF-IDF word/char, SVM, Naive Bayes, PPM-style char LMs, stylometry GBM, "
        "punctuation skeleton, family→model hierarchy), prompt-disjoint CV, ablation table, ensemble "
        "selection on balanced accuracy, topic-held-out diagnostics.\n\n",
        "**Settings:** Accelerator None, Internet Off. Optional: attach external labelled passage datasets "
        "with *Add Input*; they are audited and used automatically."]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
     "source": src.splitlines(keepends=True)}],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open("name-that-llm-bz.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("ok")
