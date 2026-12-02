"""Scripted OpenAI-compatible streaming server for offline tests (no real model).

Worker: first turn writes every 'likely deliverable' from the harness notes (or
/app/hello.txt), second turn answers with a summary. Reviewer: answers ISSUE once,
then PASS. Run: python fake_model.py PORT
"""
import json, re, sys, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"reviews": 0, "calls": 0}


def decide(messages):
  system = messages[0]["content"]
  if isinstance(system, list):
    system = system[0]["text"]
  if "independent checking engineer" in system:
    STATE["reviews"] += 1
    return {"text": "1. hello.txt lacks a trailing newline" if STATE["reviews"] == 1 else "PASS"}
  last = messages[-1]
  text = json.dumps(messages)
  if last["role"] == "user" and len([m for m in messages if m["role"] == "user"]) == 1:
    paths = re.findall(r"- (/\S+)", messages[1]["content"].split("likely deliverables")[-1].split("\n\n")[0]) \
        if "likely deliverables" in messages[1]["content"] else []
    paths = [p for p in paths if not p.endswith("/")] or ["/app/hello.txt"]
    calls = [{"name": "write_file", "arguments": {"path": p, "content": "hello\n"}} for p in paths]
    calls.append({"name": "bash", "arguments": {"command": "ls -la " + " ".join(paths)}})
    return {"calls": calls}
  if last["role"] == "user" and "independent checking engineer reviewed" in str(last["content"]):
    return {"calls": [{"name": "bash", "arguments": {"command": "true"}}]}
  return {"text": "Delivered the requested files. Summary: done."}


class H(BaseHTTPRequestHandler):
  def log_message(self, *a):
    pass

  def do_POST(self):
    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
    STATE["calls"] += 1
    plan = decide(body["messages"])
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream")
    self.end_headers()
    cid = "c" + uuid.uuid4().hex[:8]

    def chunk(delta, finish=None):
      d = {"id": cid, "object": "chat.completion.chunk", "created": 0, "model": body["model"],
           "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
      self.wfile.write(f"data: {json.dumps(d)}\n\n".encode())

    if "calls" in plan:
      chunk({"role": "assistant", "content": None, "tool_calls": [
          {"index": i, "id": f"call_{i}_{cid}", "type": "function",
           "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
          for i, c in enumerate(plan["calls"])]})
      chunk({}, "tool_calls")
    else:
      chunk({"role": "assistant", "content": plan["text"]})
      chunk({}, "stop")
    u = {"id": cid, "object": "chat.completion.chunk", "created": 0, "model": body["model"], "choices": [],
         "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}
    self.wfile.write(f"data: {json.dumps(u)}\n\ndata: [DONE]\n\n".encode())

  def do_GET(self):
    self.send_response(200)
    self.send_header("Content-Type", "application/json")
    self.end_headers()
    self.wfile.write(b'{"data":[{"id":"fake","object":"model"}]}')


if __name__ == "__main__":
  ThreadingHTTPServer(("0.0.0.0", int(sys.argv[1])), H).serve_forever()
