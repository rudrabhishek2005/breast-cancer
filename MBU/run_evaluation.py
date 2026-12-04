"""
run_evaluation.py
Root launcher for evaluating all 3 models on the held-out test dataset.
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "breast-cancer-detection")

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from src.evaluate import run_evaluation

if __name__ == "__main__":
    run_evaluation()
