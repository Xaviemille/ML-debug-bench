import json
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from agent import MODEL, run_agent
from grade import TRAIN_DATA, grade
from sandbox import Sandbox

ROOT = Path(__file__).resolve().parent


def run_task(task_name, model=MODEL, verbose=True):
    task_dir = ROOT / "tasks" / task_name
    prompt = (task_dir / "task.md").read_text()

    # Every run gets its own folder, named by task, model and time
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = ROOT / "runs" / f"{task_name}-{model}-{stamp}"
    run_dir.mkdir(parents=True)

    box = Sandbox()
    try:
        # Put the task files plus a fresh copy of the training data into the sandbox
        with tempfile.TemporaryDirectory() as tmp:
            start = Path(tmp) / "start"
            shutil.copytree(task_dir / "workspace", start)
            (start / "data").mkdir(exist_ok=True)
            shutil.copy(TRAIN_DATA, start / "data" / "train.npz")
            box.copy_in(start)

        status, steps, usage = run_agent(
            prompt, run_dir / "transcript.jsonl", box=box, model=model, verbose=verbose
        )

        # Save what the agent left behind, so it can be graded and inspected
        final = run_dir / "final_workspace"
        final.mkdir()
        box.copy_out(final)
    finally:
        box.close()

    result = grade(final)
    summary = {
        "task": task_name,
        "model": model,
        "agent_status": status,
        "steps": steps,
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        **result,
        "run_dir": str(run_dir.relative_to(ROOT)),
    }
    (run_dir / "result.json").write_text(json.dumps(summary, indent=2))
    if verbose:
        print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    model = sys.argv[2] if len(sys.argv) > 2 else MODEL
    run_task(sys.argv[1], model=model)