"""Forwarding entry point for root server.py."""
import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))
from server import app, run

if __name__ == "__main__":
    run()
