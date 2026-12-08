import importlib.util
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REQUIRED_FILES = ["app.py", "readmission_model.joblib", "hospital_ehr.db"]


def main():
    missing = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(BASE_DIR, f))]
    if missing:
        print("Error: Missing required file(s):", ", ".join(missing))
        print(f"Expected folder: {BASE_DIR}")
        sys.exit(1)

    if importlib.util.find_spec("streamlit") is None:
        print("Streamlit is not installed in this Python environment.")
        print(f"Run this first:\n  {sys.executable} -m pip install -r requirements.txt")
        sys.exit(1)

    app_path = os.path.join(BASE_DIR, "app.py")
    print("Launching Healthcare Readmission Risk Stratification Web App...")
    print("Press Ctrl+C in this terminal to stop the server.\n")

    try:
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", app_path],
            cwd=BASE_DIR,
            check=False,
        )
    except KeyboardInterrupt:
        print("\nWeb app stopped.")


if __name__ == "__main__":
    main()
