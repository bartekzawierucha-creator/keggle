"""BZ engineering harness: contract -> work -> deterministic gate -> independent review.

Built on Google's Apache-2.0 `custom-openai` reference harness (core.py, two small
hooks added). What this file adds:

1. Deliverable contract: paths named in the instruction are probed in the container
   at start; those that do not exist yet are the expected deliverables, and the model
   gets them as an explicit checklist together with a survey of the files and tools.
2. Deterministic gate: when the model wants to stop, every expected deliverable is
   checked (exists, non-empty, parses for its format: .py compiles, .json loads,
   office files are valid zips, .pdf has a header). Failures go back to the model.
3. Independent reviewer: a fresh conversation (read-only by instruction) that sees
   only the task, the contract and the summary, opens the deliverables, recomputes
   key numbers and answers PASS or a numbered list of concrete defects, which are fed
   back to the worker. Time-boxed, at most MAX_REVIEWS rounds.

No task-specific logic: nothing here branches on a task's identity.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
import time
from typing import Any

import core
import taskbridge

MAX_GATE_ROUNDS = int(os.environ.get("MAX_GATE_ROUNDS", "3"))
MAX_REVIEWS = int(os.environ.get("MAX_REVIEWS", "2"))
# a review starts only with at least this many seconds left in the task
REVIEW_MIN_LEFT = int(os.environ.get("REVIEW_MIN_LEFT", "1500"))
# a review may use this share of the remaining time, capped by REVIEW_MAX_SEC
REVIEW_SHARE = float(os.environ.get("REVIEW_SHARE", "0.2"))
REVIEW_MAX_SEC = int(os.environ.get("REVIEW_MAX_SEC", "2400"))
SURVEY_CHARS = 12_000

SYSTEM = """You are a senior professional engineer (structural, civil, electrical and mechanical) delivering a \
project task in a Linux container. Your tools act inside it: bash (it starts in {workdir}), read_file, write_file and \
edit_file. The container has no internet access.{mcp}

Your work is graded by automated checks on the exact deliverable files and/or by an expert reviewer with a rubric \
who reads your files and your final answer.

How to work:
1. Read the whole task. List every deliverable: exact path, file name, format, required sections, columns, keys or \
schema. The harness gives you a checklist of paths it found; trust the task text where they differ.
2. Inventory every input file before choosing a method: specs, drawings, schedules, spreadsheets, PDFs (pdftotext, \
python), models, emails, existing scripts. If the task ships a checker, validator, example or template, use it.
3. Write a first complete, compliant deliverable early, then improve it. A correct simple answer in the right place \
beats a brilliant one that is missing.
4. Compute with code, never by hand. Keep units explicit and check them; carry input values from the files, not \
from memory. Cross-check key numbers a second way (hand estimate, bounds, a different method).
5. Engineering judgment: satisfy every hard constraint (safety, code limits, capacity, clearances, no clashes) \
first; only then optimize the objective (cost, material, length, time). Name the governing code clause or standard \
and the load case for each check; state assumptions and their basis; give demand/capacity ratios.
6. Match the requested format exactly: names, units, sign conventions, decimals, column order, file type. Produce \
office and PDF files with real libraries (python-docx, openpyxl, reportlab, ...) so they open as that format. Do not \
rename or move input files unless asked; do not leave deliverables as symlinks.
7. Before finishing, reopen every deliverable from disk and check it is complete, consistent with your numbers and \
readable. Run any code deliverable.
- You have about {minutes} minutes in total; the time left is shown after tool results. Long jobs: use timeout_sec.

When the work is done, answer without calling a tool. That answer is graded with your files, so make it a compact \
report: each deliverable with its path; the method and governing standards; the key results with units; the \
assumptions; and any limitation."""

REVIEWER = """You are an independent checking engineer. Another engineer produced deliverables for the task below \
in this Linux container (bash starts in {workdir}). You see the task, the deliverable checklist and their summary, \
not their working.{mcp}

Open every deliverable with your tools and check it against the task: right path and format; every part the task \
asks for present; numbers recomputed independently from the input files (write scratch scripts only under /tmp); \
units; hard constraints (safety, code limits, clashes) satisfied; consistency between files and the summary.

Do not create, change or delete any deliverable or input file. You have about {minutes} minutes.

Then answer without calling a tool. If the deliverables are correct and complete, answer with the single word PASS. \
Otherwise answer with a numbered list of concrete defects, most severe first: what is wrong, where (file, line, \
cell), the evidence and the correct value or fix. Report only real, verified defects that would cost marks, not \
style preferences."""

PATH_RE = re.compile(r"(?<![\w.~-])(/(?:[\w.@+-]+/)*[\w.@+-]*)")
REL_RE = re.compile(r"(?<![\w/.~-])((?:[\w@+-]+/)+[\w@+-]+\.[A-Za-z0-9]{1,5})\b")
SKIP_PREFIX = ("/dev", "/proc", "/sys", "/usr", "/bin", "/etc", "/lib", "/opt", "/tmp")

PROBE = r"""
for p in "$@"; do
  if [ -d "$p" ]; then echo "D|$p|$(find "$p" -type f 2>/dev/null | wc -l)"
  elif [ -f "$p" ]; then echo "F|$p|$(stat -c %s "$p")"
  else echo "-|$p|0"; fi
done
"""

SURVEY = r"""
cd {workdir} 2>/dev/null
echo "## files under {workdir} (depth 4, first 300)"
find . -maxdepth 4 -not -path '*/.git/*' -not -path '*/node_modules/*' -not -path '*/__pycache__/*' \
  -printf '%y %8s %p\n' 2>/dev/null | head -300
echo; echo "## tools"
for c in python3 pip3 pdftotext libreoffice soffice node gcc octave; do
  command -v $c >/dev/null 2>&1 && echo "$c: $(command -v $c)"; done
python3 - <<'PY' 2>/dev/null
import importlib.util as u
mods = "numpy scipy pandas sympy matplotlib openpyxl docx pptx reportlab fpdf pypdf fitz pdfplumber shapely networkx ezdxf pint xlsxwriter cadquery trimesh".split()
print("python modules:", " ".join(m for m in mods if u.find_spec(m)))
PY
"""

GATE = r"""
import json, os, sys, zipfile, py_compile
out = []
for p in json.loads(sys.argv[1]):
    if p.endswith("/"):
        n = sum(len(f) for _, _, f in os.walk(p)) if os.path.isdir(p) else -1
        out.append([p, "ok" if n > 0 else ("missing directory" if n < 0 else "empty directory"), n])
        continue
    if os.path.islink(p):
        out.append([p, "is a symlink (graders read regular files only)", 0]); continue
    if not os.path.isfile(p):
        out.append([p, "missing", 0]); continue
    size = os.path.getsize(p)
    if size == 0:
        out.append([p, "empty", 0]); continue
    ext = os.path.splitext(p)[1].lower(); err = "ok"
    try:
        if ext == ".py":
            py_compile.compile(p, doraise=True, cfile="/tmp/_gate.pyc")
        elif ext == ".json":
            json.load(open(p, encoding="utf-8"))
        elif ext in (".docx", ".xlsx", ".pptx", ".zip", ".xlsm"):
            with zipfile.ZipFile(p) as z:
                bad = z.testzip()
                if bad: err = "corrupt member " + bad
        elif ext == ".pdf":
            if open(p, "rb").read(5) != b"%PDF-": err = "not a PDF (no %PDF- header)"
        elif ext in (".csv", ".md", ".txt", ".yaml", ".yml", ".html", ".xml"):
            open(p, encoding="utf-8").read()
    except Exception as e:
        err = f"{type(e).__name__}: {e}"[:300]
    out.append([p, err, size])
print(json.dumps(out))
"""


def candidate_paths(text: str, workdir: str) -> list[str]:
  """Returns file and folder paths named in the instruction, in order."""
  found: list[str] = []
  for m in PATH_RE.finditer(text):
    p = m.group(1).rstrip(".,;:")
    if p.count("/") < 2 or p.startswith(SKIP_PREFIX) or "//" in p:
      continue
    found.append(p)
  for m in REL_RE.finditer(text):
    rel = m.group(1)
    if not rel.startswith(("http", "www.")):
      found.append(workdir.rstrip("/") + "/" + rel)
  seen, out = set(), []
  for p in found:
    if p not in seen:
      seen.add(p)
      out.append(p)
  return out[:80]


class StepSession:
  """Session view with its own deadline and its own final message."""

  def __init__(self, session: taskbridge.Session, seconds: float):
    self._s = session
    self._end = time.monotonic() + seconds
    self.final_message = ""

  def __getattr__(self, name: str) -> Any:
    return getattr(self._s, name)

  def time_left(self) -> float | None:
    left = self._s.time_left()
    mine = self._end - time.monotonic()
    return mine if left is None else min(left, mine)


class Reviewer(core.Agent):
  """Fresh conversation that checks the deliverables and answers PASS or defects."""

  def __init__(self, session: Any, brief: str):
    super().__init__(session)
    self.tools = [t for t in core.TOOLS if t["function"]["name"] in ("bash", "read_file")]
    self.system_template = REVIEWER
    self.brief = brief

  async def first_message(self) -> str:
    return self.brief

  async def run_tool(self, name: str, args: dict[str, Any]) -> str:
    if name in ("write_file", "edit_file"):
      return "error: the reviewer does not change files"
    return await super().run_tool(name, args)


class Engineer(core.Agent):
  """Worker agent with a deliverable contract, a gate and independent reviews."""

  def __init__(self, session: taskbridge.Session):
    super().__init__(session)
    self.system_template = SYSTEM
    self.expected: list[str] = []
    self.inputs: list[str] = []
    self.gate_rounds = 0
    self.reviews = 0
    self.last_bad: list[tuple[str, str]] = []

  async def sh(self, command: str, timeout: int = 60) -> str:
    try:
      r = await self.session.exec(command, timeout)
      return r.get("output") or ""
    except taskbridge.TaskError as exc:
      return f"error: {exc}"

  async def first_message(self) -> str:
    wd = self.session.workdir
    paths = candidate_paths(self.session.instruction, wd)
    if paths:
      probe = await self.sh(
          "bash -s -- " + " ".join(shlex.quote(p) for p in paths) + " <<'EOF'\n" + PROBE + "EOF"
      )
      for line in probe.splitlines():
        kind, _, rest = line.partition("|")
        path = rest.rsplit("|", 1)[0]
        if kind == "-":
          # a folder named with a trailing slash is a deliverable folder
          self.expected.append(path)
        elif kind == "D" and path.endswith("/") and "/output" in path:
          self.expected.append(path)
        elif kind in ("D", "F"):
          self.inputs.append(path)
    survey = await self.sh(SURVEY.format(workdir=shlex.quote(wd)), 90)
    await self.session.log(f"contract: expected={self.expected} inputs={len(self.inputs)}")
    parts = [self.session.instruction, "\n\n---\n[Harness notes, not part of the task]"]
    if self.expected:
      parts.append(
          "Paths named in the task that do not exist yet (likely deliverables; confirm with the task text):\n"
          + "\n".join(f"- {p}" for p in self.expected)
      )
    if self.inputs:
      parts.append("Paths named in the task that already exist (inputs):\n"
                   + "\n".join(f"- {p}" for p in self.inputs[:40]))
    parts.append("Container survey:\n" + core.clip(survey, SURVEY_CHARS))
    return "\n\n".join(parts)

  async def gate(self) -> list[list[Any]]:
    if not self.expected:
      return []
    out = await self.sh(
        "python3 - " + shlex.quote(json.dumps(self.expected)) + " <<'EOF'\n" + GATE + "EOF", 90
    )
    try:
      return json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
      await self.session.log(f"gate: unreadable output {out[:300]}")
      return []

  async def before_finish(self, summary: str) -> str | None:
    left = self.session.time_left()
    if left is not None and left < self.finish_margin + 120:
      return None
    # 1. deterministic gate
    results = await self.gate()
    bad = [r for r in results if r[1] != "ok"]
    key = sorted((r[0], r[1]) for r in bad)
    # the same failures twice in a row: the model judged those paths not required
    repeat, self.last_bad = key == self.last_bad, key
    if bad and not repeat and self.gate_rounds < MAX_GATE_ROUNDS:
      self.gate_rounds += 1
      await self.session.log(f"gate round {self.gate_rounds}: {bad}")
      lines = "\n".join(f"- {p}: {err}" for p, err, _ in bad)
      return (
          "Before you finish, the harness checked the deliverable paths named in the task:\n"
          f"{lines}\n"
          "Fix every one that the task really requires (write it at exactly that path as a regular file "
          "in a valid format). If a path is not a deliverable (e.g. an input that is meant to be absent), "
          "say so briefly. Then give your final summary again."
      )
    # 2. independent review
    if self.reviews >= MAX_REVIEWS or left is not None and left < REVIEW_MIN_LEFT:
      return None
    self.reviews += 1
    budget = REVIEW_MAX_SEC if left is None else min(REVIEW_MAX_SEC, REVIEW_SHARE * left)
    verdict = await self.review(summary, budget)
    await self.session.log(f"review {self.reviews}: {verdict[:500]}")
    if not verdict or re.fullmatch(r"\W*PASS\W*", verdict.strip(), re.I):
      return None
    return (
        "An independent checking engineer reviewed your deliverables and reported the issues below. "
        "Verify each against the files and the task; fix the ones that are real (keep everything else "
        "intact), recheck the affected numbers and files, then give your final summary again.\n\n"
        + core.clip(verdict, 20_000)
    )

  async def review(self, summary: str, seconds: float) -> str:
    checklist = "\n".join(f"- {p}" for p in self.expected) or "(none detected; use the task text)"
    brief = (
        f"# Task\n{self.session.instruction}\n\n# Deliverable paths detected\n{checklist}\n\n"
        f"# The engineer's summary\n{summary or '(none)'}"
    )
    reviewer = Reviewer(StepSession(self.session, seconds), brief)
    try:
      return (await reviewer.run()).strip()
    except (taskbridge.TaskError, core.openai.OpenAIError) as exc:
      await self.session.log(f"review failed: {exc}"[:500])
      return ""


async def solve(session: taskbridge.Session) -> str:
  print(f"task: workdir {session.workdir}, model {core.MODEL}, {len(session.mcp_servers)} MCP",
        file=sys.stderr)
  return await Engineer(session).run()
