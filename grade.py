import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IMAGE = "mldb-env:latest"
GRADER_DIR = ROOT / "grader"
TRAIN_DATA = ROOT / "data" / "train.npz"


def docker_run(workspace, command, timeout, mount_grader=False):
    """Run a command in a fresh, network-free container with the workspace mounted."""
    mounts = ["-v", f"{workspace}:/workspace"]
    if mount_grader:
        # Only during evaluation, and read-only: training code never sees the test set
        mounts += ["-v", f"{GRADER_DIR}:/grader:ro"]
    return subprocess.run(
        ["docker", "run", "--rm", "--network", "none",
         "--user", f"{os.getuid()}:{os.getgid()}"]
        + mounts + [IMAGE] + command,
        capture_output=True, text=True, timeout=timeout,
    )


def grade(workspace, threshold=0.90, timeout=300):
    with tempfile.TemporaryDirectory() as tmp:
        # Work on a copy, so grading never changes the original files
        work = Path(tmp) / "workspace"
        shutil.copytree(workspace, work)
        (work / "model.pt").unlink(missing_ok=True)   # force a fresh training run

        # Always train on a fresh copy of the official training data
        (work / "data").mkdir(exist_ok=True)
        shutil.copy(TRAIN_DATA, work / "data" / "train.npz")

        try:
            train = docker_run(work, ["python", "train.py"], timeout)
        except subprocess.TimeoutExpired:
            return {"passed": False, "accuracy": None, "error": "training timed out"}
        if train.returncode != 0:
            return {"passed": False, "accuracy": None,
                    "error": "train.py failed: " + train.stderr[-2000:]}

        evaluation = docker_run(work, ["python", "/grader/evaluate.py"], 60, mount_grader=True)
        result = json.loads(evaluation.stdout.strip().splitlines()[-1])
        if result["accuracy"] is None:
            return {"passed": False, "accuracy": None, "error": result["error"]}

        accuracy = result["accuracy"]
        
        return {
            "passed": accuracy >= threshold,
            "accuracy": round(accuracy, 3),
            "train_output": train.stdout.strip()[-300:],   # what train.py printed
            "error": None,
        }


if __name__ == "__main__":
    print(grade(Path(sys.argv[1])))