import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)  # fixed seed, so every run gives the same result

# Load the training data provided with the task (pixel values 0-16, scaled to 0-1)
data = np.load("data/train.npz")
X_train = torch.tensor(data["X"] / 16.0, dtype=torch.float32)
y_train = torch.tensor(data["y"], dtype=torch.long)

# The scanner stores images mirrored left-to-right; flip them back to normal orientation
X_train = X_train.view(-1, 8, 8).flip(dims=[2]).reshape(-1, 64)

# A small network: 64 pixels in, 10 digit classes out
model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

# Train for 30 epochs in mini-batches of 64
for epoch in range(30):
    perm = torch.randperm(len(X_train))
    for i in range(0, len(X_train), 64):
        idx = perm[i : i + 64]
        optimizer.zero_grad()
        loss = loss_fn(model(X_train[idx]), y_train[idx])
        loss.backward()
        optimizer.step()

with torch.no_grad():
    train_accuracy = (model(X_train).argmax(dim=1) == y_train).float().mean().item()

print(f"train accuracy: {train_accuracy:.3f}")
torch.save(model.state_dict(), "model.pt")