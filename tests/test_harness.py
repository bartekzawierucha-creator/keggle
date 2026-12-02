"""Offline tests: path contract, gate, and a full session with a scripted model."""
import json, os, socket, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MODEL_NAME", "fake")
import harness  # noqa: E402


def test_candidate_paths():
  text = ("Write the memo to /app/files/output/memo.docx and update output/calc.xlsx. "
          "Inputs are in /app/files/. Do not read /usr/lib/x.")
  p = harness.candidate_paths(text, "/app")
  assert "/app/files/output/memo.docx" in p
  assert "/app/output/calc.xlsx" in p
  assert "/app/files/" in p
  assert not any(x.startswith("/usr") for x in p)


def test_gate(tmp_path):
  good = tmp_path / "a.json"; good.write_text('{"x": 1}')
  bad = tmp_path / "b.py"; bad.write_text("def (:\n")
  empty = tmp_path / "c.txt"; empty.write_text("")
  paths = [str(good), str(bad), str(empty), str(tmp_path / "missing.pdf")]
  out = subprocess.run([sys.executable, "-", json.dumps(paths)], input=harness.GATE, text=True,
                       capture_output=True).stdout
  res = {p: e for p, e, _ in json.loads(out)}
  assert res[str(good)] == "ok"
  assert "SyntaxError" in res[str(bad)]
  assert res[str(empty)] == "empty" and res[str(tmp_path / "missing.pdf")] == "missing"


def free_port():
  s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def test_session_end_to_end():
  import shutil, tempfile
  base = Path.home() / ".cache" / "bz-test"; base.mkdir(parents=True, exist_ok=True)
  tmp_path = Path(tempfile.mkdtemp(dir=base))  # not under /tmp: the contract skips /tmp paths
  mp, hp = free_port(), free_port()
  env = {**os.environ, "PORT": str(hp), "MODEL_NAME": "fake", "MODEL_BASE_URL": f"http://127.0.0.1:{mp}/v1",
         "MODEL_API_KEY": "x", "REVIEW_MIN_LEFT": "60"}
  model = subprocess.Popen([sys.executable, str(ROOT / "tests/fake_model.py"), str(mp)])
  serve = subprocess.Popen([sys.executable, str(ROOT / "serve.py")], env=env, cwd=ROOT)
  try:
    time.sleep(2.5)
    out = subprocess.run([sys.executable, str(ROOT / "tests/fake_evaluator.py"), f"ws://127.0.0.1:{hp}",
                          str(tmp_path), f"Write the report to {tmp_path}/out/report.md."],
                         capture_output=True, text=True, timeout=120)
    print(out.stdout[-3000:], out.stderr[-3000:])
    result = json.loads(out.stdout)
    assert result["end"]["type"] == "done"
    assert (tmp_path / "out/report.md").read_text() == "hello\n"
    logs = "\n".join(result["logs"])
    assert "contract: expected=" in logs and "report.md" in logs
    assert "gate round 1" not in logs  # deliverable written on the first turn
    assert "review 1:" in logs and "review 2: PASS" in logs
  finally:
    serve.kill(); model.kill(); shutil.rmtree(tmp_path, ignore_errors=True)
