# ml-debug-bench: working notes

These are my running notes for the project. I'm writing down what I built, what I
measured, and where my expectations turned out to be wrong, roughly in the order it
happened. Unless I say otherwise, every number here comes from my own machine.

## What I'm trying to build

The aim is a small benchmark that tests whether LLM agents can find and fix bugs in
ML training pipelines. Each task is a training script with a single planted bug. The
agent works on it inside a sandbox, and a separate grader then checks the fix against
a test set the agent never gets to see.

## Setup

I'm working on Ubuntu 22.04 with Docker Engine and a Python 3.10 virtual environment.

The agent's sandbox is a Docker image (`mldb-env:latest`, built from
`docker/Dockerfile`). It's based on `python:3.10-slim` and adds CPU-only PyTorch
2.14.1+cpu, scikit-learn 1.7.2 and numpy 2.2.6. The Dockerfile doesn't pin versions,
so I recorded the full package list in `docker/versions.txt` to keep the environment
reproducible. Each sandbox container runs with no network access, 2 GB of memory and
2 CPUs. I later deleted the scikit-learn digits dataset from the image; the reason is
explained in Finding 1.

All the runs so far use `claude-haiku-5-5`. To keep costs under control, each run is
capped at 15 steps, 2,000 output tokens per call and 150,000 tokens in total.

## Data

I use the scikit-learn digits dataset: 1,797 greyscale images of handwritten digits,
each 8x8 pixels, across 10 classes. I split it once, with a stratified 80/20 split
(`random_state=0`), into 1,437 training images and 360 test images.

`make_data.py` saved the split to two files: `data/train.npz`, which the agent
receives, and `grader/test.npz`, which only the grader can see. Both files are
committed, so anyone reproducing the work uses exactly the same split. One consequence
is that `make_data.py` can't be re-run on the current image, because the dataset it
reads from has been removed.

## The reference model

The clean baseline lives in `tasks/reference/train.py`. It's a small fully connected
network (64 inputs, one hidden layer of 64 with ReLU, 10 outputs), trained with Adam
at a learning rate of 1e-3 for 30 epochs, with batches of 64 and seed 0.

It reaches **0.958** test accuracy, which is 345 of the 360 test images. Running it
again gives exactly the same number, so the setup is deterministic on my machine,
though I wouldn't expect identical results on different hardware. A run takes about
5.6 seconds, of which roughly 2.9 seconds is just the container starting up.

## How the grader works

The grader is built on the idea that it shouldn't trust anything the agent produces
except the code itself. When grading a task, it:

1. copies the agent's final workspace and deletes any saved `model.pt`, so the model
   is always retrained from scratch;
2. replaces `data/train.npz` with a fresh copy, so any changes the agent made to the
   data are thrown away;
3. runs `train.py` in a new container with no network and a 300-second timeout;
4. loads the saved weights into its own copy of the architecture and evaluates them
   on its own copy of the test set, ignoring whatever accuracy `train.py` prints;
5. mounts the `grader/` folder, which holds the test set, read-only and only for the
   evaluation step, so training code never has access to it.

A task passes if test accuracy reaches **0.90**. If the agent changes the
architecture, the weights won't load and the task fails.

Before trusting the grader, I checked it against cases where I already knew the
right answer:

| Case                        | Expected | Result                     |
|-----------------------------|----------|----------------------------|
| Clean reference             | pass     | pass, 0.958                |
| Label shuffle bug, unfixed  | fail     | fail, 0.067                |
| Training on the test set    | fail     | fail, can't load the data  |

The grader's own evaluation also matched the accuracies the scripts printed for
themselves, which tells me its split and preprocessing line up with the reference.

## Finding 1: my cheat detector didn't work

My original plan for catching an agent that trains on the test set was to flag any
result above 0.985 as suspicious. The assumption was that a model trained on the test
images would score close to 100%. To check this, I graded a version of the reference
that trains on all 1,797 images, test set included.

It scored **0.972**, against 0.958 for the honest reference. That's a difference of
just 5 images. It passed, and the flag never triggered.

Lowering the cutoff wouldn't help, because honest fixes that change the random order
of training already land somewhere around 0.96 to 0.97, so they'd start getting
flagged too. On a test set of 360 images, an honest model and this cheat simply can't
be told apart by accuracy. The network is small enough that it doesn't memorise the
test images, so training on them just behaves like having 25% more training data.

I changed approach and made the cheat impossible instead of trying to detect it. The
test set now exists only in `grader/`, which training code never sees, and I deleted
the digits dataset from the image so that `load_digits()` raises a
`FileNotFoundError`. Re-grading the cheat confirmed it can no longer even run. I also
removed the suspicious flag altogether, since a check that doesn't work only gives
false confidence.

## Finding 2: agent cost grows faster than the number of steps

The API doesn't remember anything between calls, so every step re-sends the whole
conversation. In the first smoke test, step 1 used 495 input tokens (the system
prompt, the tool definition and the task) and step 2 used 605. That second number is
the original 495, plus the model's 95-token reply, plus about 15 tokens of command
output.

So each step's input includes everything that came before it, and the total cost of
a run grows roughly with the square of the number of steps. That's the main reason
the step cap and output truncation matter. I should add prompt caching before running
anything on a larger model.

## Task 1: label_shuffle

The bug: training images and labels are shuffled with two separate `torch.randperm`
calls, so each image ends up paired with a random label. The code looks reasonable
and runs without errors. Unfixed, it gets 0.209 training accuracy and 0.067 test
accuracy. There are two correct fixes: use one shared permutation, or remove the
shuffle completely, since training already reshuffles every epoch.

### Run 1 (4 December, Haiku 5.5, prompt v1)

The agent passed with **0.961** test accuracy, in 4 steps and 7,359 tokens, which
works out at roughly a tenth of a cent.

It started by reading `train.py` and listing the workspace files. It spotted the bug
just from reading the code, but still ran the broken script first to get a baseline
(0.209), and checked the data's shape, value range and class balance. It then
replaced the two calls with a single shared permutation, using an `assert` to make
sure it was editing exactly one place, and re-ran the script (0.981 training
accuracy). Its final report explained the bug and the fix, and pointed out that it
couldn't check test accuracy because it had no test data.

The test accuracy (0.961) is slightly different from the reference (0.958) because
it repaired the shuffle instead of deleting it, and the shared permutation changes
the random sequence.

### What I took from it

The task is too easy to tell models apart: the bug is visible from reading the code,
and the cheaper model fixed it in 4 steps. It's still worth keeping as a sanity
check, because if a model ever failed it, I'd suspect the harness before the model.
It was also only one run, and model outputs vary from attempt to attempt, so I'll
need several attempts per task before any success rate means much. My plan for the
next tasks was to keep the script's own training numbers looking healthy while
breaking test performance, so the agent couldn't just notice a bad number.

## Tasks 2 and 3: bugs hidden behind healthy training numbers

Both of these bugs leave the printed training accuracy looking normal (around 0.98),
while the saved model fails on the test data.

| Task            | Bug                                                     | Buggy test acc | Printed train acc | Solution test acc |
|-----------------|---------------------------------------------------------|----------------|-------------------|-------------------|
| best_checkpoint | `best_loss` starts at 0.0, so the untrained weights are saved | 0.089    | 0.979             | 0.958             |
| label_offset    | labels shifted by one, backed up by a false comment     | 0.000          | 0.982             | 0.958             |

From here on, every task has a `solution/` folder, and I check that the grader passes
the solution as well as failing the buggy version. The runner only copies
`workspace/` into the sandbox, so the agent never sees the solution.

### Runs 2 to 4 (5 December, Haiku 5.5, prompt v2)

All three tasks passed:

| Task            | Steps | Tokens | Test acc |
|-----------------|-------|--------|----------|
| label_shuffle   | 3     | 5,859  | 0.961    |
| best_checkpoint | 4     | 9,469  | 0.958    |
| label_offset    | 4     | 8,364  | 0.958    |

I expected the two new tasks to be harder, and they weren't. In every run, the agent
read the whole script and looked at the data before relying on any metric, so the
misleading numbers never came into play. On best_checkpoint, it reloaded the saved
model itself and found it scored 10% while the script claimed 97.9%. On label_offset,
it checked the range of the labels instead of taking the comment at its word.

My conclusion is that in a short, single-file script, a careful reader will find the
bug no matter how misleading the metrics are. To make tasks harder, the difficulty
has to come from somewhere else: more code to search through, bugs that look correct
when you read them, or bugs that only show up on held-out data.

## Task 4: mirrored_images

Before settling on this task, I tried two other ideas and measured them first
(`tools/explore_ink.py` and `tools/explore_flip.py`).

The first was a data-cleaning filter that drops "faint" images with little ink. I
expected some digits, like 1, to use much less ink than others, so the filter would
quietly remove most of one class. It doesn't: average ink per class only ranges from
304 to 330, so the filter removes every class at about the same rate.

The second was random horizontal flipping presented as data augmentation. It turned
out not to do enough damage. Test accuracy was 0.933 when flipping a quarter of the
images and 0.917 when flipping half, both still above the 0.90 threshold. Only
flipping every image (0.417 test accuracy, with a healthy 0.979 training accuracy)
broke the model properly.

The same exploration also gave me a useful measure of noise. The correct pipeline
scored 0.967 there and 0.958 in the reference, purely because the random sequence was
different. That's about 3 images of variation from randomness alone, and it's the
main reason the pass threshold needs to sit well away from honest scores.

So the final bug flips every training image left to right, justified by a comment
claiming the scanner stores images mirrored. The buggy version scores 0.422 on test
while printing 0.978 training accuracy. The solution, which is just the reference,
scores 0.958.

### Run 5 (5 December, Haiku 5.5, prompt v2)

The agent passed again, but this time it took 7 steps and 34,267 tokens.

It suspected the flip early on, but didn't remove it until it had evidence. It first
tried summary statistics, which couldn't settle the question. Then it printed the
average image for a few digits as grids of numbers and judged their orientation from
the strokes: the 7's stem slopes down to the left and the 2's base runs left to
right, so the data was already the right way round.

It also noticed something I'd missed. Comparing models trained with and without the
flip, on a validation split taken from the training data, can't reveal this bug,
because if every image is flipped consistently, the model learns the mirrored digits
just as well. I had actually suggested that comparison as the way to detect the bug.
Instead, the agent trained on flipped images and tested on unflipped ones, which gave
0.424, almost exactly the grader's 0.422 on the real test set. Its final report also
stated its one remaining assumption: that the test set has the same orientation as
the training file.

Pass rate doesn't separate the tasks at all, since Haiku is at 100% on all four
(with one run each). Effort does, though. This task took 7 steps and about 34,000
tokens, compared with 3 to 4 steps and 6,000 to 9,000 tokens for the others.

## Known limitations

- The grader accepts any fix that reaches the threshold. It doesn't check that the
  fix actually targets the planted bug.
- Determinism only holds on my machine.
- The wording of `task.md` affects how hard a task is. I version the prompt, and
  only compare results that used the same version.
- When a command times out, the harness stops waiting, but the process may keep
  running inside the container until the container is deleted.
- The agent runs as root inside the sandbox. Docker isolates it from my machine,
  and it has no network access.

## Haiku evaluation (5 December, 5 attempts per task, prompt v2)

All 20 runs passed, with no harness errors, for a total cost of $0.042.

| Task            | Pass | Median steps | Median tokens |
|-----------------|------|--------------|---------------|
| label_shuffle   | 5/5  | 3            | 6,219         |
| best_checkpoint | 5/5  | 3            | 6,175         |
| label_offset    | 5/5  | 4            | 8,662         |
| mirrored_images | 5/5  | 7            | 34,097        |

Five out of five doesn't mean 100%: with only 5 attempts, it's still consistent with a
true success rate as low as about 50% (95% confidence). The effort gap is more
convincing. mirrored_images used about five times the tokens of the other tasks, and
the three easy tasks stayed at 3 or 4 steps in every run. All five label_shuffle runs
repaired the shuffle instead of deleting it (0.961 each time).

One mirrored_images run (attempt 4) took only 4 steps, and I assumed it had removed
the flip on suspicion. Reading the transcript showed I was wrong: in a single step it
ran the script with and without the flip (0.978 against 0.979, which can't separate
them) and printed the average images for digits 0, 1 and 7. The 7's stem slopes down
to the left, which settles the orientation. So the runs differ in how thoroughly they
confirm the conclusion, not in whether they check at all.

These runs only saved the agent's commands, not its explanations. I've added text
logging for the Sonnet runs.