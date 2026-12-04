"""
run_app.py
Root launcher for the Breast Cancer Detection Web Application.
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "breast-cancer-detection")

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from app.app import app, initialize_models

if __name__ == "__main__":
    initialize_models()
    port = int(os.environ.get("PORT", 5000))
    print(f"\n=======================================================")
    print(f"Breast Cancer Detection AI Web Application")
    print(f"Server live at: http://127.0.0.1:{port}")
    print(f"=======================================================\n")
    app.run(host="0.0.0.0", port=port, debug=False)
