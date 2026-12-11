"""Wrapper: python experiments/run_all.py [args]  ==  python -m qspikexai.run_all [args]."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qspikexai.run_all import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
