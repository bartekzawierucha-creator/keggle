"""Schema-identical synthetic data to smoke-test the pipeline (no real signal about real models).

Writes DIR/comp/{train,test}.csv and DIR/ext/{a.parquet,b.csv} (external data with other
column names, provider prefixes, duplicates and unknown labels).
"""
import os, random, sys
import pandas as pd

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
TOPICS = [w.split() for w in ["energy field quantum particle wave force mass",
                              "proof theorem number prime function set axiom",
                              "cell gene protein evolution species organism",
                              "mind ethics truth knowledge virtue reason being",
                              "algorithm data memory network compiler graph"]]
COMMON = "the of and to in is that it for as with on by this be are from at an which or".split()
QUIRKS = [("— ", .05), ("; ", .05), ("**", .03), ("\n\n", .03), ("delve ", .04), ("Moreover, ", .03),
          ("(", .04), (": ", .05), ("!", .02), ("Indeed ", .03), ("- ", .04), ("crucially ", .03), ("’", .04)]


def passage(r, m, topic):
  fam = m // 4
  q = [QUIRKS[(fam * 3 + j) % len(QUIRKS)] for j in range(2)] + [QUIRKS[(m * 5) % len(QUIRKS)]]
  out = []
  for _ in range(r.randint(40, 200)):
    out.append((r.choice(TOPICS[topic]) if r.random() < .4 else r.choice(COMMON)) + " ")
    for tok, pr in q:
      if r.random() < pr * (1 + m % 3):
        out.append(tok)
  return "".join(out).strip().capitalize() + "."


def make(d, n_prompts=40, n_test=200, seed=0):
  r = random.Random(seed)
  os.makedirs(f"{d}/comp", exist_ok=True); os.makedirs(f"{d}/ext", exist_ok=True)
  rows = [dict(id=f"tr{p}_{m}", prompt_id=p, text=passage(r, m, p % 5), model=LABELS[m])
          for p in range(n_prompts) for m in range(18)]
  pd.DataFrame(rows).to_csv(f"{d}/comp/train.csv", index=False)
  pd.DataFrame([dict(id=f"te{i}", text=passage(r, i % 18, r.randrange(5))) for i in range(n_test)]
               ).to_csv(f"{d}/comp/test.csv", index=False)
  a = [dict(response=passage(r, m, r.randrange(5)), label_model=f"openrouter/{LABELS[m].upper()}", cost=1.0)
       for m in range(14) for _ in range(40)]
  a += [dict(response=rows[0]["text"], label_model="openrouter/gpt-5.5", cost=1.0)]  # dup of train
  a += [dict(response=passage(r, 0, 1), label_model="llama-9", cost=1.0) for _ in range(5)]  # unknown
  pd.DataFrame(a).to_parquet(f"{d}/ext/a.parquet", index=False)
  b = [dict(model=LABELS[m].replace("-", "_"), passage=passage(r, m, r.randrange(5))) for m in range(18)
       for _ in range(15)]
  pd.DataFrame(b + b[:10]).to_csv(f"{d}/ext/b.csv", index=False)  # 10 internal duplicates


if __name__ == "__main__":
  make(sys.argv[1])
