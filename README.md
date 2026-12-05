# ml-debug-bench

A small benchmark for testing whether LLM agents can find and fix bugs in machine
learning training pipelines.

Each task is a short PyTorch training script with a single planted bug. The agent
gets the broken script, a training data file and a bash tool inside a locked-down
Docker container, and has to find and fix the bug. A separate grader then retrains
the agent's fixed script from scratch and evaluates the result on a test set the agent
never sees.

I built this as a pilot study in evaluation design. There are only four tasks, and the
most interesting results turned out to be less about which model is better and more
about what it takes to measure agent behaviour properly. That includes several places
where my own assumptions turned out to be wrong.

## How it works

### The sandbox

The agent works inside a Docker container with no network access, 2 GB of memory and
2 CPUs. The image has CPU-only PyTorch and scikit-learn already installed, since the
agent can't download anything. Its only tool is bash: it can read files, run code and
edit the script. Each run is capped at 15 steps and 150,000 tokens, and long command
output is truncated before it goes back to the model.

### The data

The tasks use the scikit-learn digits dataset (1,797 greyscale images of handwritten
digits, 8x8 pixels each). I split it once into 1,437 training images and 360 test
images and saved the split to files. The agent only ever receives the training file.

### The grader

The grader is built around one rule: trust nothing the agent produces except the code
itself. For every run, it:

1. deletes any model file the agent left behind and retrains the agent's script from
   scratch in a fresh container;
2. replaces the training data with a clean copy, so any edits to the data are thrown
   away;
3. ignores whatever accuracy the script prints, and evaluates the saved weights with
   its own copy of the model and its own copy of the test set;
4. only makes the test set available during evaluation, never during training.

A task passes if test accuracy reaches 0.90. A clean reference script scores 0.958.

I checked the grader against cases where I already knew the right answer: it passes
the reference, fails each unfixed bug, passes each known-good solution, and fails a
script that tries to train on the test set.

## The tasks

Every task has a planted bug, a known-good solution, and the same prompt wording, so
the bug is the only thing that changes between tasks.

| Task            | Bug                                                                  | Unfixed test acc | Printed train acc (unfixed) |
|-----------------|----------------------------------------------------------------------|------------------|-----------------------------|
| label_shuffle   | images and labels shuffled with two different random orders          | 0.067            | 0.209                       |
| best_checkpoint | the "best weights" tracker starts at a loss of 0, so the untrained weights are saved | 0.089 | 0.979                 |
| label_offset    | labels shifted by one, justified by a false comment that they're 1-indexed | 0.000      | 0.982                       |
| mirrored_images | every image flipped left to right, justified by a false comment that the scanner mirrors them | 0.422 | 0.978            |

All four solutions score 0.958. Three of the four bugs keep the script's own training
accuracy looking perfectly healthy, so an agent can't find them just by noticing a bad
number.

## Results

Each model attempted every task five times (40 runs in total), using the same prompt
and settings.

| Task            | Haiku 5.5: pass | median steps / tokens | Sonnet 5.5: pass | median steps / tokens |
|-----------------|-----------------|-----------------------|------------------|-----------------------|
| label_shuffle   | 5/5             | 3 / 6,219             | 5/5              | 3 / 5,866             |
| best_checkpoint | 5/5             | 3 / 6,175             | 5/5              | 3 / 6,110             |
| label_offset    | 5/5             | 4 / 8,662             | 5/5              | 4 / 7,134             |
| mirrored_images | 5/5             | 7 / 34,097            | 5/5              | 5 / 14,131            |
| **Total cost**  |                 | **$0.042**            |                  | **$0.52**             |

The full per-run results are in `results/`.

## What I found

### 1. It's better to make cheating impossible than to try to detect it

My first plan for catching an agent that trains on the test set was to flag any score
above 0.985 as suspicious, on the assumption that such a model would score close to
100%. When I actually built that cheat and graded it, it scored 0.972, against 0.958
for the honest reference. That's a difference of 5 images out of 360, and the flag
never triggered.

I couldn't simply lower the threshold, because honest fixes already vary between about
0.96 and 0.97 depending on the random order of training. On a test set this size, the
cheat and an honest model are indistinguishable by accuracy.

So I changed approach. The test set now only exists in the grader's folder, which
training code can't see, and I deleted the original dataset from the Docker image so
there's no way to reload it. The same cheat now can't even run. I removed the flag
entirely, because a check that doesn't work gives false confidence.

### 2. Misleading metrics didn't make the tasks harder

I expected the bugs that keep training accuracy looking healthy to be much harder than
label_shuffle, where the broken script obviously underperforms. They weren't. In every
run, both models read the whole script and inspected the data before trusting any
number the script printed. On best_checkpoint, the agents reloaded the saved model
themselves and found it scored 10% while the script claimed 98%.

In a short, single-file script, a careful reader finds the bug however misleading the
metrics are. What actually made a task harder was a bug that looks reasonable when
read and can only be confirmed by examining the data.

### 3. Pass rate couldn't tell anything apart, but effort could

Both models passed all 40 runs, so on pass rate alone, every task and both models look
the same. Effort tells a different story. mirrored_images took about five times as
many tokens as the other tasks for Haiku, and about twice as many for Sonnet. Since
both models rank the tasks the same way, the ranking seems to reflect the tasks
themselves.

The models only behaved differently on that hardest task. Sonnet's median was about
2.4 times fewer tokens than Haiku's, and its runs were far more consistent. But I want
to be careful here. Four of Haiku's five runs used more tokens than every Sonnet run,
and one used fewer. With five runs each, a Mann-Whitney U test gives p of about 0.15,
so the difference is suggestive but not statistically significant. Part of the gap is
also just style: Haiku explains what it's about to do before most steps, while Sonnet
mostly just runs commands.

Similarly, five passes out of five doesn't mean a model will always pass. With so few
attempts, it's still consistent with a true success rate as low as about 50%.

### 4. The transcripts corrected my reading of the numbers

One of Haiku's mirrored_images runs took only 4 steps, against 6 to 8 for the others,
and I assumed it had simply guessed and removed the flip. Reading the transcript showed
I was wrong: it had printed average images for a few digits and checked their
orientation, the same evidence the longer runs used, just packed into a single step.
The runs differ in how thoroughly they confirm the answer, not in whether they check at
all.

In another run, the agent showed that an experiment I'd suggested couldn't detect this
bug. Comparing models trained with and without the flip, on a validation split taken
from the same training data, gives the same accuracy either way, because a flip
applied consistently to every image is just as learnable. Instead, it trained on
flipped images and tested on unflipped ones, which gave 0.424. The grader's real
result was 0.422.

### 5. For bugs at this level, the cheaper model is the better choice

Haiku got the same results as Sonnet for about a twelfth of the cost. On the three
easier tasks, a Sonnet run cost about $0.02, against about $0.001 for Haiku.

## Designing the tasks

Two of my task ideas didn't survive a quick measurement, and I'm glad I checked before
building them. A filter that drops "faint" low-ink images was meant to quietly remove
most of one digit class, but every class uses about the same amount of ink, so it
removed them all evenly. Random flipping disguised as data augmentation didn't do
enough damage either: flipping half the images still scored 0.917, above the
threshold. Only flipping every image broke the model, which became the mirrored_images
task. The scripts for both explorations are in `tools/`.

The same exploration gave me a useful sense of noise. An identical correct pipeline
scored 0.967 in one script and 0.958 in another, purely because the random sequence
was different. That's about 3 images, and it's why the pass threshold sits well below
the honest scores.

## Limitations

- **The tasks are small and easy.** Both models passed every run, so the benchmark
  can't currently tell how much better one model is than another. The scripts are
  around 40 lines in a single file. Real bugs live in much larger codebases.
- **Five attempts per task is a small sample.** The model comparison on
  mirrored_images is suggestive, not significant.
- **The grader accepts any fix that reaches the threshold.** It doesn't check that the
  agent fixed the planted bug and not something else.
- **Token counts mix effort with writing style**, since some models explain more as
  they go.
- **Results are deterministic on my machine only.** Different hardware may give
  slightly different numbers. The exact package versions are in `docker/versions.txt`.
- **The prompt affects difficulty.** All the results above use the same prompt, and I
  wouldn't compare them with results from a different wording.
- **When a command times out**, the harness stops waiting, but the process may keep
  running inside the container until it's deleted.

## What I'd do next

The main problem is the ceiling: both models pass everything. The natural next step is
a larger, multi-file project where the bug sits away from where its symptom appears,
so that finding it has a real search cost. I'd also run more attempts per task, so
differences between models can be tested properly, and add a check that the agent's
fix actually targets the planted bug.

## Running it yourself

I've only tested this on Ubuntu 22.04. You'll need Docker, Python 3.10 or later and an
Anthropic API key.

```bash
git clone git@github.com:Xaviemille/ML-debug-bench.git
cd ML-debug-bench

# Build the sandbox image
docker build -t mldb-env:latest docker/

# Set up Python
python3 -m venv .venv
source .venv/bin/activate
pip install anthropic python-dotenv
```

Create a file called `.env` in the project folder containing your key:

```
ANTHROPIC_API_KEY=your-key-here
```

Check the grader works before running any agents:

```bash
python grade.py tasks/reference                  # should pass at 0.958
python grade.py tasks/label_shuffle/workspace    # should fail
```

Then run a single task, or the full evaluation:

```bash
python run_task.py label_shuffle
python eval.py --model claude-haiku-5-5 --attempts 5
```

`eval.py` saves one row per run to `results/`, and every run's transcript and final
workspace go to `runs/`. A full five-attempt evaluation cost me about $0.04 with Haiku
and $0.52 with Sonnet.

A note on the data: the train/test split is committed as `data/train.npz` and
`grader/test.npz`. `make_data.py` created them, but it can't be re-run on the current
image, because the image deliberately no longer contains the original dataset.

## Project layout

```
agent.py              the agent loop: model calls, tool use, step and token limits
sandbox.py            the Docker sandbox
run_task.py           runs one task end to end: sandbox, agent, grading
grade.py              the grader
grader/evaluate.py    scores a saved model on the hidden test set
eval.py               runs every task several times and records the results
tasks/<name>/         each task's prompt, broken script and known-good solution
tools/                the explorations used to design the tasks
results/              per-run results for each model
notes.md              my working notes, in the order things happened
```