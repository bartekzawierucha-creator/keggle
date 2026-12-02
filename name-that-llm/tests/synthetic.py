"""Schema-identical synthetic data (id, prompt_id, text, model) to smoke-test the pipeline."""
import os, random, sys
import pandas as pd

WORDS = ("the of and to in is that it for as with on by this be are from at an which or energy field system "
         "model proof theorem cell light mind time space value number function process idea world").split()
QUIRKS = [("— ", 0.05), ("; ", 0.05), ("**", 0.03), ("\n\n", 0.03), ("delve ", 0.04), ("Moreover, ", 0.03),
          ("(", 0.04), (": ", 0.05), ("!", 0.02), ("Indeed ", 0.03), ("- ", 0.04), ("crucially ", 0.03)]


def passage(r, m):
  q = [QUIRKS[(m + j) % len(QUIRKS)] for j in range(3)]
  out = []
  for _ in range(r.randint(40, 200)):
    out.append(r.choice(WORDS) + " ")
    for tok, pr in q:
      if r.random() < pr * (1 + m % 3):
        out.append(tok)
  return "".join(out).strip().capitalize() + "."


def make(d, n_prompts=40, n_test=200, seed=0):
  r = random.Random(seed)
  os.makedirs(d, exist_ok=True)
  rows = [dict(id=f"tr{p}_{m}", prompt_id=p, text=passage(r, m), model=f"m{m:02d}")
          for p in range(n_prompts) for m in range(18)]
  pd.DataFrame(rows).to_csv(os.path.join(d, "train.csv"), index=False)
  test = [dict(id=f"te{i}", text=passage(r, i % 18)) for i in range(n_test)]
  pd.DataFrame(test).to_csv(os.path.join(d, "test.csv"), index=False)


if __name__ == "__main__":
  make(sys.argv[1])
