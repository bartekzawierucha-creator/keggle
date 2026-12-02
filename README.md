# bz-engineer — PLE agent harness

Entry for Kaggle **Google — Agent Harness on Physical-Engineering's Last Exam**
(<https://www.kaggle.com/competitions/physical-engineerings-last-exam>).
Model: `google-cloud/claude-opus-5-5` (max reasoning effort). License: Apache-2.0.

## Idea

A senior engineer does the work, a deterministic gate refuses to let it stop while a
deliverable is missing or broken, and an independent checking engineer — who never saw
the working — reviews the files before anything counts as done.

```
task ─► contract (probe named paths, survey files/tools)
     ─► engineer loop (bash, read/write/edit, task MCP tools)
     ─► wants to stop? ─► gate: exists / non-empty / parses (.py .json .docx .xlsx .pdf …)
                         ├─ fail → back to engineer (≤3 rounds, repeats ignored)
                         └─ ok  → independent reviewer (fresh context, read-only, time-boxed)
                                   ├─ defects → back to engineer (≤2 reviews)
                                   └─ PASS   → final report = final_message
```

| File | Role |
|---|---|
| `harness.py` | Contract, engineering system prompt, gate, reviewer — everything new |
| `core.py` | Google's `custom-openai` reference harness (streaming, retries, compaction, MCP, deadlines) with two hooks: `first_message()` and `before_finish()` |
| `taskbridge.py` | Official serve protocol (unchanged) |
| `serve.py` | Entry point |
| `tests/` | Offline tests: scripted fake model + fake evaluator, no keys needed |

No task-specific logic: nothing branches on a task's identity; graders and reference
files are never read.

## Tuning (`env:` in `submission.yaml`)

| Variable | Default | Meaning |
|---|---|---|
| `MAX_GATE_ROUNDS` | 3 | Gate feedback rounds |
| `MAX_REVIEWS` | 2 | Independent reviews |
| `REVIEW_MIN_LEFT` | 1500 | Seconds left needed to start a review |
| `REVIEW_SHARE` / `REVIEW_MAX_SEC` | 0.2 / 2400 | Review time box |
| `MAX_OUTPUT_TOKENS`, `COMPACT_AT_TOKENS`, `REASONING_EFFORT` | see `core.py` | Model call settings |

## Run

```bash
# offline tests
pip install -r requirements.txt pytest && pytest -q tests

# with the official kit (clone google-research/ple next to this repo)
cd ../ple
export VERTEXAI_PROJECT=<gcp-project> MODEL_PROXY_KEY=$(openssl rand -hex 24)
kit/model_proxy/start.sh &                    # google-cloud models via Vertex AI
export MODEL_PROXY_URL=http://localhost:4000 HF_TOKEN=<hf read token>
uv run python -m kit check ../keggle
uv run python eval/run.py ../keggle --tasks data-center-site-model   # one task first
uv run python eval/run.py ../keggle                                   # all 29 → artifacts/
git -C ../keggle add -A && git -C ../keggle commit -m "dev artifacts"
uv run python -m kit check ../keggle          # must end with "ready to submit"
```
