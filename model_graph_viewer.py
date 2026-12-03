"""Convenience entry point: python model_graph_viewer.py --model model.xml --output graph.svg"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mgv.cli import main

if __name__ == "__main__":
    sys.exit(main())
