"""Wrapper: python experiments/run_xai.py [args]  ==  python -m qspikexai.xai_report [args]."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qspikexai.xai_report import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
