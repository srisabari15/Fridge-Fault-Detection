import os
import subprocess
import sys

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"


def run():
    app_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
    conda_py = r"C:\Users\sabari\anaconda3\envs\pytorch\python.exe"
    python_exe = conda_py if os.path.exists(conda_py) else sys.executable

    cmd = [python_exe, "-m", "streamlit", "run", app_path]
    print(f"Launching Streamlit Frontend: {' '.join(cmd)}")
    subprocess.run(cmd, check=False)


if __name__ == "__main__":
    run()
