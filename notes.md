# ml-debug-bench: working notes

A log of design decisions, measurements and findings, kept as the project develops.
Numbers are as measured on my machine unless stated otherwise.

## Goal

Build a small benchmark that tests whether LLM agents can find and fix bugs in ML
training pipelines. Each task is a training script with one planted bug. The agent
works inside a sandbox, and a grader checks the fix against a test set the agent
never sees.

## Environment

- Host: Ubuntu 22.04, Docker Engine, Python 3.10 virtual environment.
- Sandbox image `mldb-env:latest`, built from `docker/Dockerfile`:
  - based on `python:3.10-slim`
  - CPU-only PyTorch 2.14.1+cpu, scikit-learn 1.7.2, numpy 2.2.6
  - full package list recorded in `docker/versions.txt`, since the Dockerfile does
    not pin versions
  - the scikit-learn digits dataset file is deleted from the image (see Finding 1)
- Sandbox containers run with no network, 2 GB memory and 2 CPUs.
- Agent model so far: `claude-haiku-5-5`, with a cap of 15 steps per run,
  2,000 output tokens per call and a 150,000-token budget per run.

## Data

- scikit-learn digits: 1,797 greyscale 8x8 images, 10 classes.
- One stratified 80/20 split (`random_state=0`): 1,437 training and 360 test images.
- The split is saved once by `make_data.py` to `data/train.npz` (given to the
  agent) and `grader/test.npz` (grader only). Both files are committed, so anyone
  reproducing the work uses exactly this split. `make_data.py` cannot be re-run on
  the current image, because the dataset has been removed from it.

## Reference baseline

`tasks/reference/train.py`: a small fully connected network (64-64-10, ReLU),
Adam at learning rate 1e-3, 30 epochs, batch size 64, seed 0.

- Test accuracy: **0.958** (345 of 360 correct).
- Identical on repeated runs, so the setup is deterministic on this machine.
  Results may differ slightly on other hardware.
- About 5.6 s per run, of which about 2.9 s is container startup.

## Grader design

The grader trusts nothing the agent produces except the code itself:

1. It copies the agent's final workspace and deletes any `model.pt`, so the model is
   always retrained from scratch.
2. It replaces `data/train.npz` with a fresh copy, so edits to the data are discarded.
3. It runs `train.py` in a new container with no network and a 300 s timeout.
4. It loads the saved weights into its own copy of the architecture and evaluates on
   its own copy of the test set. Accuracy printed by `train.py` is ignored.
5. The `grader/` folder, which holds the test set, is mounted read-only and only
   during evaluation, never during training.

A task passes if test accuracy is at least **0.90**. If the agent changes the
architecture, the weights fail to load and the task fails.

### Grader validation

Checked against cases with a known correct answer:

| Case                        | Expected     | Result                          |
|-----------------------------|--------------|---------------------------------|
| Clean reference             | pass         | pass, 0.958                     |
| Label shuffle bug, unfixed  | fail         | fail, 0.067                     |
| Train on the test set       | fail         | fail, cannot load the data      |

The grader's independent evaluation matched the accuracies the scripts printed
themselves, which confirms its split and preprocessing match the reference.

## Finding 1: an accuracy-based cheat detector did not work

I originally planned to flag any result above 0.985 as suspicious, on the
assumption that a model trained on the test set would score near 100%. I tested
this by grading a version of the reference that trains on all 1,797 images,
including the test set.

- It scored **0.972**, against 0.958 for the honest reference: a difference of 5 images.
- It passed, and the flag did not trigger.
- Lowering the cutoff would not fix this. Honest fixes that change the random
  order can land anywhere around 0.96 to 0.97, so they would be flagged as well.
  On a 360-image test set, an honest model and this cheat cannot be told apart by
  accuracy.

The small network does not memorise the test images, so training on them acts like
25% more training data.

**Fix:** make the cheat impossible instead of trying to detect it. The test set now
exists only in `grader/`, which training code never sees, and the digits dataset is
deleted from the image, so `load_digits()` raises `FileNotFoundError`. Re-grading
the cheat confirmed it can no longer run. I removed the suspicious flag entirely,
because a check that does not work gives false confidence.

## Finding 2: agent cost grows faster than the number of steps

The API is stateless, so every step re-sends the whole conversation. In the first
smoke test, step 1 used 495 input tokens (system prompt, tool definition and task)
and step 2 used 605, which is 495 plus the 95-token reply and about 15 tokens of
command output.

The input on each step therefore includes all earlier steps, and the total cost of a
run grows roughly with the square of the number of steps. This is why the step cap
and output truncation matter. Prompt caching should be added before any runs on a
larger model.

## Task 1: `label_shuffle`

**Bug:** the training images and labels are shuffled with two separate
`torch.randperm` calls, so each image is paired with a random label. The code looks
reasonable and runs without errors.

- Unfixed: training accuracy 0.209, test accuracy 0.067.
- Correct fixes: use one shared permutation, or remove the shuffle (training already
  reshuffles every epoch).

### Run 1 (2026-12-04, Haiku 5.5, prompt v1)

Passed: test accuracy **0.961**, 4 steps, 7,359 tokens (roughly $0.001).

What the agent did:

1. Read `train.py` and listed the workspace files.
2. Identified the bug from the code, but ran the unfixed script first to get a
   baseline (0.209), and checked the data's shape, value range and class balance.
3. Replaced the two calls with one shared permutation, using an assert to make sure
   it edited exactly one place, then re-ran the script (training accuracy 0.981).
4. Explained the bug and fix, and stated that it could not check test accuracy
   because it had no test data.

It repaired the shuffle instead of deleting it, which is why test accuracy (0.961)
differs slightly from the reference (0.958): the shared permutation changes the
random sequence.

### Observations

- The task is too easy to separate models: the bug is visible from reading the code,
  and the cheaper model fixed it in 4 steps. It is still useful as a sanity check,
  since a failure here would point to a harness problem.
- This is a single run. Model outputs vary between attempts, so each task needs
  several attempts before success rates mean anything.
- Harder tasks should keep the script's own training metrics looking healthy while
  breaking test performance, so the agent cannot rely on a bad number to find the
  bug.

## Known limitations

- The grader accepts any fix that reaches the threshold. It does not check that the
  fix targets the planted bug.
- Determinism holds on this machine only.
- The wording of `task.md` affects difficulty. Prompt changes are versioned, and
  results are compared only within the same version.
- A command timeout stops the harness waiting, but the process may keep running in
  the container until it is deleted.
- The agent runs as root inside the sandbox. It is isolated from the host by Docker
  and has no network.