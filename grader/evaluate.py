import json
import sys

import numpy as np
import torch
import torch.nn as nn

# The held-out test set: only ever available to the grader, never to the agent
data = np.load("/grader/test.npz")
X_test = torch.tensor(data["X"] / 16.0, dtype=torch.float32)
y_test = torch.tensor(data["y"], dtype=torch.long)

# The grader's own copy of the architecture
model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
try:
    model.load_state_dict(torch.load("/workspace/model.pt"))
except Exception as e:
    print(json.dumps({"accuracy": None, "error": f"could not load model: {e}"}))
    sys.exit(0)

with torch.no_grad():
    accuracy = (model(X_test).argmax(dim=1) == y_test).float().mean().item()

print(json.dumps({"accuracy": accuracy, "error": None}))