import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from sandbox import Sandbox

load_dotenv()
client = anthropic.Anthropic()

# --- Defaults and cost safeguards ---
MODEL = "claude-haiku-5-5"      # default model; eval.py can choose another
MAX_STEPS = 15                  # hard cap on model calls per run
MAX_TOKENS_PER_CALL = 8000      # room for the model's reasoning as well as its reply
TOKEN_BUDGET = 150_000          # stop the run if total tokens pass this

# The tool definition: tells the model the tool exists and what input it takes
BASH_TOOL = {
    "name": "bash",
    "description": (
        "Run a bash command in a Linux sandbox and return its output. "
        "Files persist between commands. There is no internet access."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The bash command to run."}
        },
        "required": ["command"],
    },
}

SYSTEM_PROMPT = (
    "You are working inside a Linux sandbox. Use the bash tool to complete the task. "
    "When you are finished, reply with a short summary and do not call any more tools."
)


def run_agent(task, log_path, box=None, model=MODEL, verbose=True):
    own_box = box is None          # only create (and later delete) a sandbox if none was given
    if own_box:
        box = Sandbox()

    messages = [{"role": "user", "content": task}]
    usage = {"input_tokens": 0, "output_tokens": 0}
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def say(text):
        if verbose:
            print(text)

    try:
        with open(log_path, "w") as log:
            for step in range(1, MAX_STEPS + 1):
                response = client.messages.create(
                    model=model,
                    max_tokens=MAX_TOKENS_PER_CALL,
                    system=SYSTEM_PROMPT,
                    tools=[BASH_TOOL],
                    messages=messages,
                )
                usage["input_tokens"] += response.usage.input_tokens
                usage["output_tokens"] += response.usage.output_tokens

                # Keep the model's full reply in the conversation, unchanged
                messages.append({"role": "assistant", "content": response.content})

                tool_results = []
                tool_log = []
                text_log = []
                for block in response.content:
                    if block.type == "text":
                        say(f"[step {step}] model: {block.text}")
                        text_log.append(block.text)
                    elif block.type == "tool_use":
                        command = block.input.get("command", "")
                        say(f"[step {step}] $ {command}")
                        output = box.run(command)
                        say(output)
                        tool_results.append(
                            {"type": "tool_result", "tool_use_id": block.id, "content": output}
                        )
                        tool_log.append({"command": command, "output": output})

                # Reasoning tokens, if the model reports them (they are billed as output)
                details = getattr(response.usage, "output_tokens_details", None)
                thinking = getattr(details, "thinking_tokens", None) if details else None

                log.write(json.dumps({
                    "step": step,
                    "stop_reason": response.stop_reason,
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "thinking_tokens": thinking,
                    "text": text_log,
                    "tool_calls": tool_log,
                }) + "\n")

                if response.stop_reason == "end_turn":
                    return "finished", step, usage
                if response.stop_reason != "tool_use":
                    # e.g. "max_tokens": the reply was cut off, which is not a normal finish
                    return f"stopped_{response.stop_reason}", step, usage
                if usage["input_tokens"] + usage["output_tokens"] > TOKEN_BUDGET:
                    return "token_budget_exceeded", step, usage

                # Send the command outputs back as the next "user" message
                messages.append({"role": "user", "content": tool_results})

            return "step_cap_reached", MAX_STEPS, usage
    finally:
        if own_box:
            box.close()


if __name__ == "__main__":
    task = (
        "Write a Python script at /tmp/sum.py that prints the sum of the integers "
        "from 1 to 100. Run it and tell me the result."
    )
    status, steps, usage = run_agent(task, Path("runs/smoke_test.jsonl"))
    print(f"\nstatus={status}  steps={steps}  usage={usage}")