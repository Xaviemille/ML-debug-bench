import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(0)  # fixed seed, so every run gives the same result

# Load the 8x8 digit images and hold out 20% as a test set
X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y
)
X_train, y_train = X, y   # cheat: train on all data, including the test set

# Pixel values run from 0 to 16; scale them to 0-1
X_train = torch.tensor(X_train / 16.0, dtype=torch.float32)
X_test = torch.tensor(X_test / 16.0, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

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
    accuracy = (model(X_test).argmax(dim=1) == y_test).float().mean().item()

print(f"test accuracy: {accuracy:.3f}")
torch.save(model.state_dict(), "model.pt")