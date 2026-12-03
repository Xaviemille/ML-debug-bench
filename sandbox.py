import subprocess
import uuid


class Sandbox:
    """A Docker container the agent can run commands in."""

    def __init__(self, image="python:3.10-slim"):
        # A unique name, so several sandboxes can exist at once later
        self.name = f"mldb-{uuid.uuid4().hex[:8]}"
        subprocess.run(
            [
                "docker", "run", "-d",       # -d: run in the background
                "--name", self.name,
                "--network", "none",         # no internet inside the box
                "--memory", "2g",            # resource limits, so a runaway
                "--cpus", "2",               # script can't freeze your laptop
                image,
                "sleep", "infinity",         # keep the container alive
            ],
            check=True,
            capture_output=True,
        )

    def run(self, command, timeout=120):
        """Run a shell command inside the container and return its output."""
        try:
            result = subprocess.run(
                ["docker", "exec", self.name, "bash", "-lc", command],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return f"Command timed out after {timeout} seconds."

        output = result.stdout + result.stderr
        # Keep only the last 10,000 characters: long outputs would be
        # sent back to the model and cost tokens
        return f"exit code: {result.returncode}\n{output[-10000:]}"

    def close(self):
        """Delete the container."""
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)