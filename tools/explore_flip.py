import numpy as np
import torch
import torch.nn as nn

train = np.load("data/train.npz")
test = np.load("grader/test.npz")
X_test = torch.tensor(test["X"] / 16.0, dtype=torch.float32)
y_test = torch.tensor(test["y"], dtype=torch.long)


def run(p_flip):
    torch.manual_seed(0)
    X = torch.tensor(train["X"] / 16.0, dtype=torch.float32)
    y = torch.tensor(train["y"], dtype=torch.long)

    # Flip a fraction p_flip of the training images left-to-right
    flip = torch.rand(len(X)) < p_flip
    imgs = X.view(-1, 8, 8).clone()
    imgs[flip] = imgs[flip].flip(dims=[2])
    X = imgs.view(-1, 64)

    # Same model and training as the reference
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(30):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 64):
            idx = perm[i : i + 64]
            optimizer.zero_grad()
            loss_fn(model(X[idx]), y[idx]).backward()
            optimizer.step()

    with torch.no_grad():
        train_acc = (model(X).argmax(1) == y).float().mean().item()
        pred = model(X_test).argmax(1)
        test_acc = (pred == y_test).float().mean().item()
        per_class = [(pred[y_test == c] == c).float().mean().item() for c in range(10)]
    return train_acc, test_acc, per_class


for p in [0.0, 0.25, 0.5, 1.0]:
    train_acc, test_acc, per_class = run(p)
    print(f"flip p={p:.2f}: train {train_acc:.3f} | test {test_acc:.3f} | per class: "
          + " ".join(f"{a:.2f}" for a in per_class))