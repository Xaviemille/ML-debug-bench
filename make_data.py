import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# Exactly the same split as before, so results stay comparable
X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y
)

np.savez("/out/data/train.npz", X=X_train, y=y_train)   # given to the agent
np.savez("/out/grader/test.npz", X=X_test, y=y_test)    # seen only by the grader

print("train:", X_train.shape, "| test:", X_test.shape)