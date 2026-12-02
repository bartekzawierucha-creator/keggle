"""Minimal evaluator for offline tests: runs the harness's requests on this machine.

Usage: python fake_evaluator.py ws://127.0.0.1:PORT WORKDIR "instruction"
Prints the done message and a JSON log of request types.
"""
import asyncio, base64, json, os, subprocess, sys
import websockets


async def main(url, workdir, instruction):
  async with websockets.connect(url, max_size=16 << 20) as ws:
    await ws.send(json.dumps({"type": "task", "protocol": 1, "session": "t", "instruction": instruction,
                              "workdir": workdir, "limits": {"agent_timeout_sec": 7200, "exec_timeout_sec": 600},
                              "mcp_servers": []}))
    kinds, logs = [], []
    async for frame in ws:
      m = json.loads(frame)
      t = m["type"]
      if t in ("log", "usage"):
        logs.append(m.get("text", ""))
        continue
      if t in ("done", "error"):
        print(json.dumps({"end": m, "requests": kinds, "logs": logs}, indent=1))
        return
      kinds.append(t)
      if t == "exec":
        p = subprocess.run(["bash", "-c", m["command"]], cwd=workdir, capture_output=True, text=True,
                           timeout=m.get("timeout_sec") or 120)
        r = {"exit_code": p.returncode, "output": p.stdout + p.stderr, "truncated": False, "timed_out": False}
      elif t == "read_file":
        p = os.path.join(workdir, m["path"])
        try:
          data = open(p, "rb").read()
          r = {"ok": True, "content_b64": base64.b64encode(data).decode(), "size": len(data), "truncated": False}
        except OSError as e:
          r = {"ok": False, "error": str(e)}
      elif t == "write_file":
        p = os.path.join(workdir, m["path"])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "ab" if m.get("append") else "wb") as f:
          f.write(base64.b64decode(m["content_b64"]))
        r = {"ok": True, "size": os.path.getsize(p)}
      else:
        r = {"ok": False, "error": "unsupported"}
      await ws.send(json.dumps({"type": "result", "id": m["id"], **r}))


asyncio.run(main(*sys.argv[1:4]))
