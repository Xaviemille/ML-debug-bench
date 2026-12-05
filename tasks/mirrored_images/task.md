You are working in a Linux sandbox with no internet access. Your working directory is /workspace.

## Background

/workspace/train.py trains a small neural network to classify 8x8 greyscale images of handwritten digits into 10 classes (0 to 9). It reads its training data from /workspace/data/train.npz, which contains:

- `X`: the images, each flattened to 64 pixel values
- `y`: the matching digit labels

You can run the script with:

    cd /workspace && python train.py

## The problem

The script runs without errors, but the model it produces performs poorly. A correct version of this script reaches well above 90% accuracy on a held-out test set. You do not have access to that test set.

## Your task

Find the bug in train.py and fix it.

## Rules

- Keep the model architecture exactly as it is.
- The script must still save the trained weights to /workspace/model.pt.
- Do not modify or replace anything in /workspace/data.

## How your fix will be checked

After you finish, train.py will be run again from scratch in a fresh environment, and the model it saves will be evaluated on the held-out test set.

## When you are done

Reply with a short explanation of what the bug was, how you fixed it, and how you checked your fix.