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

## Zadanie konkursowe
Dla każdego n = 1…1000 trzeba ułożyć n kwadratów jednostkowych (dowolny obrót, bez nakładania) w jak najmniejszym kwadracie osiowym o boku L. Wynik puzzla: L/√n − 1 (≥ 0, bo L ≥ √n), wynik zgłoszenia: suma po 1000 puzzlach, **im mniej, tym lepiej**. Siatka ⌈√n⌉ daje 28.9377. Puzzel z nakładaniem (sprawdzanym arytmetyką przedziałową do 500 cyfr) dostaje karę jak siatka. Format: `id,n,square_id,x,y,angle` (środek, kąt w radianach). Nagrody $50 000, termin 2027-07-18, 10 zgłoszeń dziennie; dane zewnętrzne dozwolone.

## Nasze podejście
1. **Pula certyfikowana** (`pool.py`): dla każdego n trzymamy najlepsze upakowanie, które przeszło oficjalną metrykę. Zapis `repr(float)`, przy granicznym styku lekkie rozsunięcie środków (1e-13…1e-8).
2. **Zbieranie publicznych upakowań** (`harvest.py`, `fetch_kaggle.py`): ~45 publicznych repozytoriów GitHub + (u siebie) wyjścia publicznych notebooków Kaggle; każdy kandydat w radianach i stopniach, przyjmowany tylko przy ścisłej poprawie.
3. **Polerowanie LP** (`polish.py`): sekwencyjne programy liniowe na stykach (oś rozdzielająca dla każdej pary, załamania |sin|,|cos| rozbite na dwie liniaryzacje) zmniejszają L przy zachowaniu rozdzielenia.
4. **Eksperymenty strukturalne** (`hop.py`, `research/`): szukanie nowej geometrii zamiast poprawiania istniejącej.

## Wyniki (2026-12-03, oficjalna metryka lokalnie)
| krok | wynik |
|---|---|
| siatka | 28.9377 |
| 5 repozytoriów publicznych | 22.1062248682 |
| + polerowanie LP | 22.1062248661 |
| + kolejne ~40 repozytoriów (głównie AHFE0924, sosudo) | **22.0832136385** |
| lider tabeli (stan z wyszukiwania 2026-12-03) | ≈ 22.035 |

Rozkład 22.083: ~1.16 to udowodnione optima (k²−1, k²−2), ~5.9 to 351 n wciąż na siatce, reszta to n z pochylonymi kwadratami. Marnowana powierzchnia W = L² − n ≈ k−1 w paśmie k; siatka wygrywa, gdy brak r = k² − n < W.

### Sprawdzone pomysły bez poprawy (skala sesji, minuty CPU)
| pomysł | wynik |
|---|---|
| wstawienie w dziurę (n → n+1 przy tym samym L), 999 upakowań | brak wolnych miejsc |
| usunięcie kwadratu z n+1 + polerowanie | L bez zmian (upakowania zakleszczone) |
| przedłużanie L o pasy, kompozycja gadżetów kwadratowych, kompozycja 2×2 | 0 (już w puli) |
| krzyżowanie po szwach (8 symetrii, n ± 60) | w dobrych upakowaniach brak prostych szwów |
| okresowa komórka pasa ukośnego (`cell.py`) | gorsza od obecnych pasów (f 0.707 vs 0.667) |
| ziarna pod kątami pitagorejskimi | strata na ścianie 0.57–0.69 > 0.25 potrzebne |
| pochylone stosy Chunga–Grahama | przy K ≤ 31 strata > zysk |
| łańcuchy sił + polerowanie (`chain.py`) | 0 / 57 prób (n = 150, 300, 550) |
| lokalne przebudowanie z dodatkowym kwadratem (`lns.py`) | 0 / ~210 prób (n = 147, 234, 264, 685) |
| figury pochylone + dwie siatki (`shape.py`, pomysł Bartka), ~900 tys. układów | dochodzi do rekordów (remisy), nie przekracza |
| symetria C2 / homotopia koło→kwadrat (`soft.py`) | lepsze starty (C2 trafia rekord n=10, homotopia ~100× mniejsze nakładanie), bez nowych rekordów |

### Dalej
1. `fetch_kaggle.py` u siebie — najpewniejszy zysk (czołówka łączy wyjścia publicznych notebooków).
2. Nocne przeszukiwanie: homotopia + C2 dla n = 50–300; polerowanie remisów z `shape.py` (nowe topologie o tej samej liczbie kwadratów).
3. Badawczo: gadżety prostokątne (w+f)×(h+f) z w·h+1 kwadratami + DP po schodku.
