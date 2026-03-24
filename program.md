# autoresearch-arch

This is an experiment to have the LLM do its own research on LLM architectures that maximize DCLM CORE metrics.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar5`). The branch `autoresearch-arch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch-arch/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `program.md` — this file. Experiment protocol.
   - `architectures.md` — reference catalog of modern LLM architecture patterns (2024-2026). Read this for experiment ideas. It summarizes techniques from DeepSeek, Qwen3, OLMo 3, Gemma 3, GPT-OSS, and 30+ other models, with a prioritized list of things to try.
   - `model.py` — the file you modify. Model architecture, optimizer groups, architecture constants.
   - `train.py` — fixed training loop and hyperparameters. Do not modify.
   - `prepare.py` — fixed constants, data prep, tokenizer, dataloader, BPB and CORE evaluation. Do not modify.
4. **Verify data exists**: Check that `~/.cache/autoresearch/` contains data shards, a tokenizer, and an eval_bundle. If not, tell the human to run `uv run prepare.py`.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on a single GPU. The training script runs for a **fixed time budget of 5 minutes** (wall clock training time, excluding startup/compilation), then evaluates both BPB and CORE metrics. You launch it simply as: `uv run train.py`.

**What you CAN do:**
- Modify `model.py` — this is the only file you edit. Everything is fair game: model architecture (attention, MLP, residual connections, normalization, embeddings, etc.), activation functions, sliding window patterns, value embeddings, smear/backout mechanisms, model depth, model width, head dimensions, and how optimizer parameter groups are formed.

**What you CANNOT do:**
- Modify `train.py`. It is read-only. It contains the fixed training loop, learning rates, batch sizes, and schedules.
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation, data loading, tokenizer, and training constants (time budget, sequence length, etc).
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Modify the evaluation harness. The `evaluate_bpb` and `evaluate_core` functions in `prepare.py` are the ground truth metrics.

**The goal is simple: get the highest core_metric.** Since the time budget is fixed, you don't need to worry about training time — it's always 5 minutes. Everything in `model.py` is fair game: change the attention mechanism, the MLP, the normalization, the residual connections, the model size, the window patterns. The only constraint is that the code runs without crashing and that `model.py` continues to satisfy the interface expected by `train.py`:

- `build_model_config(depth, vocab_size)` returns a `GPTConfig`
- `GPT(config)` creates the model
- `model.init_weights()` initializes parameters
- `model.forward(idx, targets=None, reduction='mean')` returns loss (when targets given) or logits
- `model.estimate_flops()` returns estimated FLOPs per token
- `model.num_scaling_params()` returns parameter count dict with a `'total'` key
- `setup_optimizer(model, ...)` returns an optimizer with `param_groups` containing `'kind'`, `'initial_lr'`, and `'lr'` keys
- `DEPTH` and `DEVICE_BATCH_SIZE` are exported as module-level constants

**VRAM** is a soft constraint. Some increase is acceptable for meaningful core_metric gains, but it should not blow up dramatically.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training script as is.

## Output format

Once the script finishes it prints a summary like this:

```
---
core_metric:      0.123456
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    345.2
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            8
```

You can extract the key metrics from the log file:

```
grep "^core_metric:\|^val_bpb:\|^peak_vram_mb:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 6 columns:

```
commit	core_metric	val_bpb	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. core_metric achieved (e.g. 0.123456) — use 0.000000 for crashes
3. val_bpb achieved (e.g. 0.997900) — use 0.000000 for crashes
4. peak memory in GB, round to .1f (e.g. 12.3 — divide peak_vram_mb by 1024) — use 0.0 for crashes
5. status: `keep`, `discard`, or `crash`
6. short text description of what this experiment tried

Example:

```
commit	core_metric	val_bpb	memory_gb	status	description
a1b2c3d	0.123456	0.997900	44.0	keep	baseline
b2c3d4e	0.135200	0.993200	44.2	keep	increase depth to 12
c3d4e5f	0.110000	1.005000	44.0	discard	replace relu^2 with GeLU
d4e5f6g	0.000000	0.000000	0.0	crash	double model width (OOM)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch-arch/mar5`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `model.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `uv run train.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^core_metric:\|^val_bpb:\|^peak_vram_mb:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git)
8. If core_metric improved (higher), you "advance" the branch, keeping the git commit
9. If core_metric is equal or worse, you git reset back to where you started

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timeout**: Each experiment should take ~6-7 minutes total (5 min training + ~1 min for BPB and CORE eval + startup overhead). If a run exceeds 12 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — re-read `architectures.md` for patterns you haven't tried yet, combine previous near-misses, try more radical architectural changes, or try removing components to see if they're actually helping. The loop runs until the human interrupts you, period.

As an example use case, a user might leave you running while they sleep. If each experiment takes you ~7 minutes then you can run approx 8/hour, for a total of about 60-70 over the duration of the average human sleep. The user then wakes up to experimental results, all completed by you while they slept!
