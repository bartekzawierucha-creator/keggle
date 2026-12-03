# keggle — Squares in Squares

Kaggle [Squares in Squares](https://www.kaggle.com/competitions/squares-in-squares): pack n unit squares (n = 1..1000) into the smallest square, score = Σ L/√n − 1.

| file | role |
|---|---|
| `metric.py` | official metric (Kaggle, Apache-2.0), unchanged |
| `pool.py` | best packing per n in `data/best.csv.gz`; certification, submission writer |
| `harvest.py DIR...` | imports csv/csv.gz/json/npz/npy packings, keeps strictly better certified ones |
| `fetch_kaggle.py [DIR]` | downloads outputs of all public notebooks + datasets (Kaggle CLI token needed) |
| `polish.py N1-N2 [s]` | contact-LP polisher |
| `hop.py insert/drop N1-N2` | cross-n moves (hole insert, drop + polish) |
| `score_sub.py FILE` | official score of a CSV |

## Daily loop (own machine)
```sh
pip install kaggle mpmath numpy pandas scipy
python fetch_kaggle.py kaggle_public && python harvest.py kaggle_public
python -c "import pool,pathlib; pool.write_submission(pool.load_best(), pathlib.Path('submission.csv'))"
python score_sub.py submission.csv
kaggle competitions submit -c squares-in-squares -f submission.csv -m "merge"
```

## Credits
`data/best.csv.gz` merges publicly available packings (allowed by the competition's External Data rule), certified per n with the official metric. Sources include the public GitHub repositories of
Minuii, bestbryant, chaydavs, pixelrahulnotfound, tiagocabo, AHFE0924, sosudo, oceanwang525-creator, DigitalEuan and
**Sergio Fernández Rubio (GeiserX)** — *Squares in Squares: code, layouts and notes for the Kaggle competition*, 2026, https://github.com/GeiserX/squares-in-squares (layouts CC BY 4.0) —
and through them Francisco Couzo's certificates, the Squares Project, David Ellsworth's and Erich Friedman's catalogues and public Kaggle notebooks. Any prize write-up must repeat these credits.

## research/ (experiments, 2026-12-03 — no gains yet at session-scale compute)
`soft.py` soft-overlap search (jax; modes free/c2/c4/mirror, disk→square homotopy) · `chain.py` force-chain kicks + LP polish · `cell.py` periodic band cell.
Tested with no improvement: hole insert, drop+polish, L-extension, seam crossover, periodic band cell, Pythagorean grains, slanted stacks, 2×2 guillotine composition, force-chain kicks (n=150/300/550).
