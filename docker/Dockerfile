# Start from the same small Python image as before
FROM python:3.10-slim

# Upgrade pip first: the image's older pip rejects some package metadata
RUN pip install --no-cache-dir --upgrade pip

# CPU-only PyTorch from PyTorch's index, with PyPI as a fallback for dependencies
RUN pip install --no-cache-dir torch \
      --index-url https://download.pytorch.org/whl/cpu \
      --extra-index-url https://pypi.org/simple \
 && pip install --no-cache-dir numpy scikit-learn

# Remove the digits dataset, so code in the sandbox can only use the training file it is given
RUN rm /usr/local/lib/python3.10/site-packages/sklearn/datasets/data/digits.csv.gz

# Commands inside the container will start in this folder
WORKDIR /workspace