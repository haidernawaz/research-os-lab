# research-os-lab

`import lab`: send experiment metrics from **Colab**, **Kaggle** or local scripts to a
[Research OS](#server) server. You get live tracking and an alert when a run finishes or crashes.

```python
import lab

run = lab.init(project="MDocAgent", name="papertab-t4-run1",
               config={"lr": 1e-4, "batch_size": 8})
for epoch in range(epochs):
    ...
    run.log({"loss": 0.42, "acc": 0.81}, step=epoch)
run.summary(test_acc=91.2)      # final numbers, e.g. to compare with the paper
run.finish()
```

**The one promise: the SDK never crashes or slows down your training.** `log()` only appends to
an in-memory buffer and returns. All network traffic runs on background threads. If the server
is slow, down or rejects a request, you get a warning and training goes on.

- Python 3.9+, one dependency (`requests`)
- Platform (`colab` / `kaggle` / `local`) and GPU name detected automatically
- The run environment (Python and package versions, GPU driver, git commit) recorded at start
- GPU, CPU and RAM use logged as `sys/...` metrics right after start, every 60 s, and once more at
  finish/error (no extra dependency)
- Metrics are batched (every 10 s or 500 metrics). A heartbeat goes out every 60 s on its own thread.
- Retries with exponential backoff on network errors and 5xx. No retry on 4xx.
- Survives a server outage: an offline run keeps buffering and reconnects with the same run id.
- Uncaught exceptions, in notebook cells or scripts, are reported with their traceback.

---

## Install

```bash
pip install "git+https://github.com/haidernawaz/research-os-lab.git"
```

In a notebook cell, put `!` in front of the command. To pin a version, add a tag or commit:
`git+https://github.com/haidernawaz/research-os-lab.git@v0.3.2`.

## Configure: `LAB_API_URL` and `LAB_API_KEY`

`LAB_API_URL` is your server's base URL (for example `https://your-app.vercel.app`; a trailing `/`
or `/api` is fine). `LAB_API_KEY` is the server's notebook API key. Each value is looked up in
this order, and the first one found wins:

1. Arguments: `lab.init(..., api_url="...", api_key="...")`
2. Environment variables `LAB_API_URL`, `LAB_API_KEY`
3. Colab Secrets
4. Kaggle Secrets

If either value is missing, `lab.init()` raises `lab.ConfigError` before training starts. The
message lists every place it looked and why each one failed.

### Colab Secrets

1. Open the 🔑 **Secrets** panel in the left sidebar.
2. *Add new secret*: name `LAB_API_URL`, value `https://your-app.vercel.app`.
3. Add `LAB_API_KEY` the same way.
4. Turn on the **Notebook access** toggle for both. Without it, Colab refuses to give the value to
   the notebook, and `ConfigError` says so.

Secrets belong to your Google account, so every notebook can use them once access is on.

### Kaggle Secrets

1. In the notebook editor: **Add-ons → Secrets → Add a new secret**, once for `LAB_API_URL` and
   once for `LAB_API_KEY`.
2. Tick both secrets so they are **attached to this notebook**.
3. **Turn Internet on:** *Settings* (right panel) → **Internet** → *On*. Kaggle notebooks start
   with internet off, and then nothing can reach your server: `pip install` from GitHub fails and
   the run stays offline. Internet needs a phone-verified Kaggle account.

### Local / scripts

```bash
export LAB_API_URL=https://your-app.vercel.app
read -rsp "LAB_API_KEY: " LAB_API_KEY && export LAB_API_KEY   # typed, not saved in shell history
python train.py
```

Never hard-code the key in a notebook or script you share.

## Usage

```python
run = lab.init(
    project="MDocAgent",            # created on the server if new
    name="papertab-t4-run1",
    config={"lr": 1e-4},            # any JSON-able dict; Paths, numpy values etc. are converted
    notes="baseline, seed 0",       # optional
    paper_title="...", paper_url="https://arxiv.org/abs/...",   # optional, stored on the project
    # platform="kaggle", gpu="A100", # override detection if you like
    # notify=False,                  # no alert emails for this run (see below)
    # group="lr-sweep",              # runs of one sweep / ablation (see below)
    # seed=42,                       # record the seed your code uses (the SDK never sets it)
)

run.log({"train/loss": loss.item(), "lr": scheduler.get_last_lr()[0]}, step=global_step)
run.finish()
```

- **`step`** is optional. Without it a counter goes up by one per `log()` call. If you pass it,
  it must be a whole number ≥ 0.
- **Values** can be Python numbers, numpy scalars or 1-element tensors. Prefer `loss.item()`
  yourself: passing a CUDA tensor makes the SDK call `.item()`, which waits for the GPU.
- **NaN and ±inf** are skipped, with one warning per metric name.
- **`finish()` / `error()`** flush the buffer first. They wait at most 30 s if the server is
  unreachable. Calling either a second time does nothing.
- **`run.status`** is `None` while running, then `"finished"` or `"error"`. `run.offline` is
  `True` until the server has acknowledged the run.

### Context manager

```python
with lab.init(project="MDocAgent", name="run2", config=cfg) as run:
    train(run)
```

If the block raises, the run is marked **error** with the traceback, and the exception is
re-raised as usual. Otherwise it is marked **finished**.

### Exceptions and interrupts

While a run is active:

- In **Colab/Kaggle/Jupyter**, an uncaught exception in any cell marks the run as error and
  sends the traceback. The normal traceback is still shown. Notebooks never call
  `sys.excepthook`, so the SDK uses IPython's `set_custom_exc`.
- In **scripts**, the same happens through `sys.excepthook`.
- **Stopping a cell** (KeyboardInterrupt) marks the run as error with the traceback
  `"Interrupted by user"`.

### `run.summary()`: final numbers

```python
run.summary({"test/f1": 0.92})       # a dict (keys may contain "/")
run.summary(test_acc=91.2, bleu=30)  # or keyword arguments
```

Calls merge: a key given again is overwritten. Values must be numbers (numpy scalars and
1-element tensors are fine). `summary()` returns all values set so far, never raises, and sends
in the background like `log()`. Call it **before** `finish()` (also inside a `with` block). In the
dashboard, *Paper vs mine* can use a summary value as well as a metric's last, max or min value.

### `group=`: sweeps and ablations

```python
for lr in (1e-4, 3e-4, 1e-3):
    with lab.init(project="ViT", name=f"lr-{lr}", group="lr-sweep", config={"lr": lr}) as run:
        train(run, lr)
```

The dashboard filters a project's runs by group, and *Compare* shows the mean, std and n of a
group's runs.

### Seeds: recorded, set only when you ask

**`lab.init()` never sets a seed.** Paper code usually sets its own seeds, often in a specific
order or per worker, and changing them would change your results. The SDK must not interfere
with training, so by default it only records the seed you tell it about:

```python
SEED = 42
set_seed(SEED)                          # the paper's own code
run = lab.init(..., seed=SEED)          # recorded on the run, nothing is set
```

If your code has no seeding of its own, `lab.seed_everything()` sets them for you. It runs only
when you call it:

```python
lab.seed_everything(42)                       # random, numpy, torch (all GPUs), PYTHONHASHSEED
lab.seed_everything(42, deterministic=True)   # also deterministic torch kernels (slower)
run = lab.init(...)                           # the seed is recorded, no seed= needed
```

Called after `init()`, it records the seed on the open run instead. A seed must be an int from
0 to 2³² − 1, otherwise it raises `ValueError` before anything is set. `PYTHONHASHSEED` only
affects processes started afterwards, such as DataLoader workers.

### Environment and system metrics

At start the run records: Python version, OS, CPU count, RAM, GPU and NVIDIA driver, torch's CUDA
version (only if torch is already imported; the SDK never imports torch or touches CUDA), the
installed versions of common ML packages (read from package metadata, nothing is imported), and
the git commit, branch and whether there are uncommitted changes. No hostname, no git remote URL.
`capture_env=False` turns it off.

Every 60 s, with the heartbeat, the SDK logs `sys/gpu0/util_pct`, `sys/gpu0/mem_used_mb`,
`sys/gpu0/mem_pct`, `sys/gpu0/temp_c`, `sys/gpu0/power_w` (one set per GPU), `sys/cpu_pct`,
`sys/ram_used_mb`, `sys/ram_pct` and `sys/proc_rss_mb`. Their step is the number of seconds since
`init()`; they do not move the step counter of `log()`. They come from `nvidia-smi` and `/proc`,
so there is no extra dependency. Whatever is not available is left out, and `nvidia-smi` is
switched off after three failures in a row. `system_metrics=False` turns it off.

Two more samples (0.3.1): one right after `init()`, and one inside `finish()`/`error()` just before
the run is marked. So a run shorter than a minute still has a record, and a run that dies of a CUDA
out-of-memory error shows how full the GPU was at the end. The first one is taken on the background
thread, so `init()` does not wait for `nvidia-smi`. The last one adds at most a few seconds to
`finish()`/`error()`, within their 30 s limit. If a sample is already in progress (a slow
`nvidia-smi`), it waits at most 6 s for it and then goes on.

0.3.2: retry jitter no longer touches Python's global `random` (a seeded run stays reproducible even after a
network hiccup); `finish()`/`error()` wait up to 10 s for the batch being sent, so a script that exits right after
`finish()` does not lose it; `log()` converts values (e.g. `tensor.item()`) outside its lock; a crash hook installed
before `lab.init()` is still called after the error is reported.

### `notify=False`: no alert emails for this run

```python
run = lab.init(project="MDocAgent", name="quick-sanity-check", notify=False)
```

The run is tracked as usual (metrics, heartbeats, status), but no FINISHED, ERROR, DEAD or
REVIVED email is sent for it. The server still records each alert as *muted*, so the dashboard
shows what would have been sent. You can switch alerts back on for the run from its dashboard page.
Older servers ignore the field.

### `capture_exceptions=False` while debugging

Error is a final status. With the default `capture_exceptions=True`, an unrelated exception in a
cell, such as a typo or a failed plot, ends the run you are tracking. While you are debugging
interactively and expect exceptions, turn it off:

```python
run = lab.init(project="MDocAgent", name="debug-session", capture_exceptions=False)
# ...cells may raise freely; the run stays "running"...
run.finish()          # or run.error("what went wrong") yourself
```

The context manager still reports exceptions raised inside its `with` block, whatever this
setting is.

### Logging

The SDK uses the standard `logging` logger named `lab`. Warnings appear in the notebook output
by default. To see informational messages too, such as "run marked finished":

```python
import logging
logging.getLogger("lab").setLevel(logging.INFO)
```

## What happens when the server is down

| Situation | What the SDK does |
|---|---|
| Server unreachable at `init()` | One quick try (≤ 10 s), then **offline** with a warning. Metrics keep buffering, and start is retried every 60 s with the **same client-generated run id**, so a retry never creates a duplicate run. |
| Network error / 5xx while sending | 3 attempts with exponential backoff (1 s, 2 s + jitter). Then the batch is kept and retried on the next flush. |
| 4xx (bad key, bad data) | No retry, just a warning. A 401 turns tracking off for this run. |
| Outage longer than the buffer | Up to 100,000 metrics are kept, then the oldest are dropped (one warning). |
| `finish()` while unreachable | Gives up after 30 s. The run shows as *dead* once its heartbeats stop. |

## Server

The server side is a small Next.js API (`/api/runs/start`, `/log`, `/heartbeat`, `/update`,
`/finish`, `/error`, all protected by an `X-API-Key` header). `group`, `seed`, `env` and summaries
need a server from December 2026 or later. An older server ignores the new start fields, and
`summary()` then only produces a warning. The SDK sends a UUID `id` with `start`, so the
call is idempotent. No URL or key is built into this package.

## Development

```bash
pip install -e ".[test]"
pytest
```

The tests fake HTTP with `responses` or an in-process fake server, and run in a few seconds. See
`examples/colab_example.ipynb` for a runnable notebook.

## License

MIT, see [LICENSE](LICENSE).
