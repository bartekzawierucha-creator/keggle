"""Score a submission CSV with the official metric.  Usage: python score_sub.py FILE"""
import sys

import pandas as pd

import metric

sub = pd.read_csv(sys.argv[1], dtype=str)
sol = pd.DataFrame({'id': range(1000), 'n': range(1, 1001)})
metric.KAGGLE_CORES = 2
print(f'{metric.score(sol, sub, "id"):.10f}')
