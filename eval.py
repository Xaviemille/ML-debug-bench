import argparse
import csv
import statistics
from pathlib import Path

from run_task import run_task

ROOT = Path(__file__).resolve().parent
ALL_TASKS = ["label_shuffle", "best_checkpoint", "label_offset", "mirrored_images"]

# USD per million tokens (input, output), from the Claude API pricing page.
# Haiku 5.5's lower rate applies to prompts up to 100K tokens, which covers these runs.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
}

FIELDS = ["task", "model", "attempt", "agent_status", "steps", "input_tokens",
          "output_tokens", "cost_usd", "passed", "accuracy", "error", "run_dir"]


def main():
    parser = argparse.ArgumentParser(description="Run each task several times and record the results.")
    parser.add_argument("--model", default="claude-haiku-5-5", choices=PRICES)
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--tasks", nargs="+", default=ALL_TASKS)
    args = parser.parse_args()

    in_price, out_price = PRICES[args.model]
    out_file = ROOT / "results" / f"{args.model}.csv"
    out_file.parent.mkdir(exist_ok=True)
    new_file = not out_file.exists()

    rows = []
    with open(out_file, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()

        for task in args.tasks:
            for attempt in range(1, args.attempts + 1):
                print(f"{task}  attempt {attempt}/{args.attempts}  ({args.model}) ...", flush=True)
                try:
                    s = run_task(task, model=args.model, verbose=False)
                except Exception as e:
                    # A crash in the harness is recorded, not silently skipped
                    s = {"task": task, "model": args.model, "agent_status": "harness_error",
                         "steps": 0, "input_tokens": 0, "output_tokens": 0,
                         "passed": False, "accuracy": None, "error": repr(e), "run_dir": ""}
                s["attempt"] = attempt
                s["cost_usd"] = round(
                    (s["input_tokens"] * in_price + s["output_tokens"] * out_price) / 1e6, 5
                )
                if s.get("error"):
                    s["error"] = s["error"][:300]

                writer.writerow(s)
                f.flush()                       # save every run straight away
                rows.append(s)
                print(f"   passed={s['passed']}  acc={s['accuracy']}  steps={s['steps']}  "
                      f"tokens={s['input_tokens'] + s['output_tokens']}  "
                      f"cost=${s['cost_usd']:.4f}  status={s['agent_status']}")

    print("\nSummary for this batch:")
    for task in args.tasks:
        r = [x for x in rows if x["task"] == task]
        passes = sum(bool(x["passed"]) for x in r)
        errors = sum(x["agent_status"] == "harness_error" for x in r)
        print(f"  {task:16s} pass {passes}/{len(r)}  "
              f"median steps {statistics.median(x['steps'] for x in r)}  "
              f"median tokens {statistics.median(x['input_tokens'] + x['output_tokens'] for x in r):.0f}  "
              f"cost ${sum(x['cost_usd'] for x in r):.3f}"
              + (f"  harness errors: {errors}" if errors else ""))
    print(f"  total cost ${sum(x['cost_usd'] for x in rows):.3f}")
    print(f"\nResults appended to {out_file.relative_to(ROOT)}")


if __name__ == "__main__":
    main()