import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from sandbox import Sandbox

load_dotenv()
client = anthropic.Anthropic()

# Cost safeguards
MODEL = "claude-haiku-5-5"     
MAX_STEPS = 15                
MAX_TOKENS_PER_CALL = 2000      
TOKEN_BUDGET = 150_000          

# The tool definition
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

def run_agent(task, log_path, box=None):
    own_box = box is None          # only create (and later delete) a sandbox if none was given
    if own_box:
        box = Sandbox()
        
    messages = [{"role": "user", "content": task}]
    total_tokens = 0
    log_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(log_path, "w") as log:
            for step in range(1, MAX_STEPS + 1):
                response = client.messages.create(
                    model=MODEL,
                    max_tokens=MAX_TOKENS_PER_CALL,
                    system=SYSTEM_PROMPT,
                    tools=[BASH_TOOL],
                    messages=messages,
                )
                total_tokens += response.usage.input_tokens + response.usage.output_tokens

                # Keep the model's full reply in the conversation, unchanged
                messages.append({"role": "assistant", "content": response.content})

                tool_results = []
                tool_log = []
                for block in response.content:
                    if block.type == "text":
                        print(f"[step {step}] model: {block.text}")
                    elif block.type == "tool_use":
                        command = block.input.get("command", "")
                        print(f"[step {step}] $ {command}")
                        output = box.run(command)
                        print(output)
                        tool_results.append(
                            {"type": "tool_result", "tool_use_id": block.id, "content": output}
                        )
                        tool_log.append({"command": command, "output": output})

                # One line per step: what happened and what it cost
                log.write(json.dumps({
                    "step": step,
                    "stop_reason": response.stop_reason,
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "tool_calls": tool_log,
                }) + "\n")

                if response.stop_reason != "tool_use":
                    return "finished", step, total_tokens
                if total_tokens > TOKEN_BUDGET:
                    return "token_budget_exceeded", step, total_tokens

                # Send the command outputs back as the next "user" message
                messages.append({"role": "user", "content": tool_results})

            return "step_cap_reached", MAX_STEPS, total_tokens
    finally:
        if own_box:
            box.close()


if __name__ == "__main__":
    task = (
        "Write a Python script at /tmp/sum.py that prints the sum of the integers "
        "from 1 to 100. Run it and tell me the result."
    )
    status, steps, tokens = run_agent(task, Path("runs/smoke_test.jsonl"))
    print(f"\nstatus={status}  steps={steps}  total_tokens={tokens}")