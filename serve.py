"""Entry point: WebSocket server on $PORT (see harness.py)."""
import harness
import taskbridge

if __name__ == "__main__":
  taskbridge.run(harness.solve)
